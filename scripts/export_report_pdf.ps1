param(
    [string]$DocxPath = "",
    [string]$PdfPath = ""
)

# Export on a Windows machine with Microsoft Word installed.  Word is used to
# refresh the TOC, PAGE and NUMPAGES fields before exporting so the PDF's table
# of contents and page numbers match the rendered document.
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$reportDir = Join-Path $projectRoot "report"
if ([string]::IsNullOrWhiteSpace($DocxPath)) {
    $DocxPath = (Get-ChildItem -LiteralPath $reportDir -Filter "*.docx" | Sort-Object Name | Select-Object -First 1).FullName
}
if ([string]::IsNullOrWhiteSpace($PdfPath)) {
    $leaf = [System.IO.Path]::GetFileNameWithoutExtension($DocxPath)
    if ($leaf.StartsWith("01-")) {
        $leaf = "02-" + $leaf.Substring(3)
    }
    $PdfPath = Join-Path ([System.IO.Path]::GetDirectoryName($DocxPath)) ($leaf + ".pdf")
}
$docx = (Resolve-Path -LiteralPath $DocxPath).Path
$pdf = [System.IO.Path]::GetFullPath($PdfPath)
$word = $null
$document = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $document = $word.Documents.Open($docx, $false, $false, $false)
    # Compact TOC styles so the detailed contents page fits on one page.
    for ($i = 1; $i -le $document.Styles.Count; $i++) {
        $style = $document.Styles.Item($i)
        if ($style.NameLocal -in @("TOC 1", "TOC 2", "TOC 3")) {
            $style.Font.Size = 10.5
            $style.ParagraphFormat.SpaceBefore = 0
            $style.ParagraphFormat.SpaceAfter = 0
            $style.ParagraphFormat.LineSpacingRule = 0
        }
    }
    if ($document.TablesOfContents.Count -gt 0) {
        $document.TablesOfContents.Item(1).Update()
    }
    $document.Fields.Update() | Out-Null
    $document.Repaginate()
    if ($document.TablesOfContents.Count -gt 0) {
        $document.TablesOfContents.Item(1).Update()
    }
    $document.Fields.Update() | Out-Null
    $document.Save()
    # 17 = wdExportFormatPDF
    $document.ExportAsFixedFormat($pdf, 17)
    Write-Output "Exported: $pdf"
}
finally {
    if ($document) { $document.Close($false) }
    if ($word) {
        $word.Quit()
        [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
    }
}
