param(
    [Parameter(Mandatory)][string]$SegmentSource,
    [Parameter(Mandatory)][string]$Output,
    [Parameter(Mandatory)][string]$WorkDirectory
)
$ErrorActionPreference = 'Stop'
# Regenerate with the same Rust toolchain as ime-bpe. Ordinary C++ builds use
# the checked-in table and do not need Rust or the training repository.
New-Item -ItemType Directory -Force -Path $WorkDirectory | Out-Null
$source = Get-Content -Raw -Encoding UTF8 -LiteralPath $SegmentSource
$source = ($source -split '#\[cfg\(test\)\]', 2)[0]
$source = $source -replace 'use serde::\{Deserialize, Serialize\};', ''
$source = $source -replace ', Serialize, Deserialize', ''
$source = $source -replace '#\[serde\(deny_unknown_fields\)\]', ''
$source += @'

fn main() {
    println!("// Generated from ime-bpe/src/segment.rs with Rust Unicode {:?}.", char::UNICODE_VERSION);
    println!("// Regenerate using tools/generate_unicode_segmentation.ps1; do not edit by hand.");
    println!("#pragma once\n#include <array>\n#include <cstdint>\n");
    println!("namespace llavon::ime::core::internal::segmentation {{");
    println!("enum class Class : std::uint8_t {{ Single, Mark, Word, Greek, Cyrillic, Hebrew, Arabic, Indic, Thai, Hangul, Emoji, OtherLetter }};");
    println!("struct ClassRange {{ char32_t first; char32_t last; Class kind; }};");
    println!("inline constexpr auto character_classes = std::to_array<ClassRange>({{");
    let config = SegmentConfig::default();
    let mut start = 0;
    let mut current = Class::Single;
    for value in 0..=0x110000 {
        let next = char::from_u32(value).map(|c| class(c, &config)).unwrap_or(Class::Single);
        if next != current || value == 0x110000 {
            if current != Class::Single {
                println!("    {{0x{:X}, 0x{:X}, Class::{:?}}},", start, value - 1, current);
            }
            start = value;
            current = next;
        }
    }
    println!("}});\n}} // namespace llavon::ime::core::internal::segmentation");
}
'@
$rustFile = Join-Path $WorkDirectory 'unicode-segmentation.rs'
$exeFile = Join-Path $WorkDirectory 'unicode-segmentation.exe'
[IO.File]::WriteAllText($rustFile, $source, [Text.UTF8Encoding]::new($false))
& rustc --edition 2024 -O $rustFile -o $exeFile
if ($LASTEXITCODE -ne 0) { throw 'Unicode generator compilation failed' }
$generated = & $exeFile
if ($LASTEXITCODE -ne 0) { throw 'Unicode generation failed' }
[IO.File]::WriteAllLines($Output, $generated, [Text.UTF8Encoding]::new($false))
