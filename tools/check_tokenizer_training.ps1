param(
    [Parameter(Mandatory)][string]$TrainingDirectory,
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [Parameter(Mandatory)][string]$TokenizerTests
)
$ErrorActionPreference = 'Stop'
$outputRoot = [IO.Path]::GetFullPath($OutputDirectory)
$trainingRoot = [IO.Path]::GetFullPath($TrainingDirectory).TrimEnd([char[]]@('\','/'))
$comparison = [StringComparison]::OrdinalIgnoreCase
if ($outputRoot.Equals($trainingRoot, $comparison) -or
    $outputRoot.StartsWith($trainingRoot + [IO.Path]::DirectorySeparatorChar, $comparison)) {
    throw 'Reference output must be outside the training repository'
}
$manifestPath = Join-Path $outputRoot 'Cargo.toml'
if ((Test-Path -LiteralPath $outputRoot) -and @(Get-ChildItem -LiteralPath $outputRoot -Force).Count -gt 0) {
    if (!(Test-Path -LiteralPath $manifestPath) -or
        ![regex]::IsMatch([IO.File]::ReadAllText($manifestPath), '(?m)^name = "tokenizer-reference"\s*$')) {
        throw 'Reference output must be empty or an existing tokenizer-reference project'
    }
}
$sourceRoot = Join-Path $outputRoot 'src'
New-Item -ItemType Directory -Force -Path $sourceRoot | Out-Null
$bpeRoot = Join-Path $TrainingDirectory 'ime-bpe/src'
$sourceHashes = @(
    Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $bpeRoot 'model.rs')
    Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $bpeRoot 'segment.rs')
    Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $TrainingDirectory 'ime-stage2/src/ime.rs')
    Get-FileHash -Algorithm SHA256 -LiteralPath $Model
)
[IO.File]::WriteAllText((Join-Path $outputRoot 'sources.json'),
    ($sourceHashes | Select-Object Path,Hash | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
Copy-Item -LiteralPath (Join-Path $bpeRoot 'model.rs') -Destination (Join-Path $sourceRoot 'model.rs')
Copy-Item -LiteralPath (Join-Path $bpeRoot 'segment.rs') -Destination (Join-Path $sourceRoot 'segment.rs')
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'tokenizer_reference.rs') -Destination (Join-Path $sourceRoot 'main.rs')
$ime = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $TrainingDirectory 'ime-stage2/src/ime.rs')
function Extract([string]$Pattern) {
    $match = [regex]::Match($ime, $Pattern, [Text.RegularExpressions.RegexOptions]::Multiline -bor [Text.RegularExpressions.RegexOptions]::Singleline)
    if (!$match.Success) { throw "Training source extraction failed: $Pattern" }
    return $match.Value
}
$sample = @'
use crate::model::{Encoder, TokenKind};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
'@
$sample += "`n" + (Extract '^pub fn is_han\(.*?^}')
$sample += "`n#[derive(Clone, Copy)]`n" + (Extract '^pub struct Unit \{.*?^}')
$sample += "`n#[derive(Default, Serialize, Deserialize)]`n" + (Extract '^pub struct Stats \{.*?^}')
$sample += "`n" + (Extract '^pub struct Vocab.*?^}')
$sample += "`nimpl<'a> Vocab<'a> {`n"
$ime = $ime.Substring($ime.IndexOf("impl<'a> Vocab<'a> {"))
foreach ($method in 'new','with_composition_token','maps_to_syllable','sample') {
    $sample += (Extract "^    pub fn $method\(.*?^    }") + "`n"
}
$sample += "}`n" + (Extract '^pub const CONTEXT_CUT:[^\r\n]*')
$sample += "`n" + (Extract '^pub fn context_start\(.*?^}')
$utf8 = [Text.UTF8Encoding]::new($false)
[IO.File]::WriteAllText((Join-Path $sourceRoot 'sample_reference.rs'), $sample, $utf8)
$manifest = @'
[package]
name = "tokenizer-reference"
version = "0.1.0"
edition = "2024"

[dependencies]
anyhow = "1"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
'@
[IO.File]::WriteAllText($manifestPath, $manifest, $utf8)
& cargo build --manifest-path $manifestPath --offline --release
if ($LASTEXITCODE -ne 0) { throw 'Training reference compilation failed' }
$cases = Join-Path $outputRoot 'reference-cases.json'
& (Join-Path $outputRoot 'target/release/tokenizer-reference.exe') $Model $cases
if ($LASTEXITCODE -ne 0) { throw 'Training reference generation failed' }
& $TokenizerTests $cases
if ($LASTEXITCODE -ne 0) { throw 'C++ tokenizer differs from training reference' }
