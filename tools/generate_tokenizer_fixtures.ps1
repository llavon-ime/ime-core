param(
    [Parameter(Mandatory)][string]$Encoder,
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$Output
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$texts = [Collections.Generic.List[string]]::new()
@(
    '', '中文iPhone4.9%😂😂 café 안녕 Привет',
    'Hello world', 'iphone', 'iphXone', 'iphne', 'iphoone',
    'ASCII_ABC-X+Y 0123456789', "a`tb`nc`r`nd",
    '这个𠮷ありがとうㄅㄆㄇ，。！？', '❤️👍🏻🇹🇼🇯🇵🇺😂😂',
    '😮‍💨❤️‍🔥👨‍👩‍👧', 'café ́x', '1️⃣',
    'ÉÀ café naïve Ελληνικά Привет שלום العربية हिन्दी ไทย 안녕 Հայերեն ქართული',
    '<BOS><BPMF_START><SEP_01>', 'a　b c', '𐐀𐐁𐐂',
    ('a' * 255), ('a' * 256), ('a' * 257), ('ab' * 300)
) | ForEach-Object { $texts.Add($_) }
$alphabet = @('中', '文', 'a', 'B', 'é', '́', '1', ' ', "`n", '-', '+', '_',
    '안', '😂', '‍', '️', 'Я', '，', '​', '🏻', '🇹', '🇼', '⃣', '𠮷', '𐐀', 'あ', 'ㄇ', 'Ω', 'א', 'ع', 'क', 'ก', 'Ա')
$random = [Random]::new(20261201)
for ($sample = 0; $sample -lt 128; ++$sample) {
    $text = [Text.StringBuilder]::new()
    for ($index = 0; $index -lt 32; ++$index) {
        [void]$text.Append($alphabet[$random.Next($alphabet.Length)])
    }
    $texts.Add($text.ToString())
}
$cases = foreach ($text in $texts) {
    # Windows PowerShell drops empty native arguments. Empty input is covered
    # directly by the C++ tests instead.
    if ($text.Length -eq 0) { continue }
    $encoded = & $Encoder encode --model $Model "--text=$text"
    if ($LASTEXITCODE -ne 0) { throw 'Reference encoder failed' }
    $parsed = $encoded | ConvertFrom-Json
    [ordered]@{ text = $text; ids = @($parsed.ids); decoded = $parsed.decoded }
}
$json = [ordered]@{ generator = 'ime-bpe reference Encoder'; cases = @($cases) } | ConvertTo-Json -Depth 5
[IO.File]::WriteAllText($Output, $json, [Text.UTF8Encoding]::new($false))
