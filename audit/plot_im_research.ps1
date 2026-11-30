param(
    [Parameter(Mandatory=$true)][string]$Phase3,
    [Parameter(Mandatory=$true)][string]$Phase5,
    [Parameter(Mandatory=$true)][string]$OutDir
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms.DataVisualization
Add-Type -AssemblyName System.Drawing
New-Item -ItemType Directory -Path $OutDir -ErrorAction Stop | Out-Null

function New-ResearchChart($Title, $Subtitle, $X, $Y) {
    $chart = New-Object System.Windows.Forms.DataVisualization.Charting.Chart
    $chart.Width = 1400
    $chart.Height = 710
    $chart.BackColor = [Drawing.Color]::White
    $area = $chart.ChartAreas.Add('plot')
    $area.AxisX.Title = $X
    $area.AxisY.Title = $Y
    $area.AxisX.MajorGrid.Enabled = $false
    $area.AxisY.MajorGrid.LineColor = [Drawing.Color]::LightGray
    foreach ($axis in @($area.AxisX, $area.AxisY)) {
        $axis.TitleFont = [Drawing.Font]::new('Segoe UI', 11)
        $axis.LabelStyle.Font = [Drawing.Font]::new('Segoe UI', 10)
    }
    $head = $chart.Titles.Add($Title)
    $head.Font = [Drawing.Font]::new('Segoe UI', 20, [Drawing.FontStyle]::Bold)
    $note = $chart.Titles.Add($Subtitle)
    $note.Font = [Drawing.Font]::new('Segoe UI', 11)
    $legend = $chart.Legends.Add('Legend')
    $legend.Docking = 'Bottom'
    $legend.Font = [Drawing.Font]::new('Segoe UI', 10)
    return $chart
}

function Add-ResearchSeries($Chart, $Name, $Color, $Type = 'Line') {
    $series = $Chart.Series.Add($Name)
    $series.ChartType = $Type
    $series.Color = [Drawing.ColorTranslator]::FromHtml($Color)
    $series.BorderWidth = 3
    return $series
}

function Save-ResearchChart($Chart, $Filename) {
    try {
        $Chart.SaveImage((Join-Path $OutDir $Filename), 'Png')
    } finally {
        $Chart.Dispose()
    }
}

$colors = @('#2854A8', '#24816A', '#B26412', '#7543A5')
$normal = Import-Csv (Join-Path $Phase5 'equity.csv') | Where-Object cost_case -EQ 'normal'
$equity = New-ResearchChart 'IM prototype cumulative net P&L' 'Normal costs. Daily cash changes summed across independently funded folds.' 'Trading date' 'Net P&L (thousand CNY)'
$drawdown = New-ResearchChart 'IM prototype drawdown' 'Normal costs. Low equity compared with each fold peak known before the day.' 'Trading date' 'Drawdown (%)'
foreach ($chart in @($equity, $drawdown)) {
    $chart.ChartAreas['plot'].AxisX.LabelStyle.Format = 'yyyy-MM'
    $chart.ChartAreas['plot'].AxisX.IntervalType = 'Months'
    $chart.ChartAreas['plot'].AxisX.Interval = 3
}
$strategyNames = @{'breakout'='Trend breakout'; 'pullback'='Trend pullback'; 'range_reversal'='Range reversal'}
$i = 0
foreach ($group in ($normal | Group-Object prototype)) {
    $pnl = Add-ResearchSeries $equity $strategyNames[$group.Name] $colors[$i]
    $dd = Add-ResearchSeries $drawdown $strategyNames[$group.Name] $colors[$i]
    $pnl.XValueType = 'DateTime'
    $dd.XValueType = 'DateTime'
    $net = 0.0
    $fold = ''
    foreach ($row in $group.Group) {
        $day = [DateTime]::ParseExact($row.date, 'yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture).ToOADate()
        $net += [double]$row.cash_change
        if ($fold -ne $row.fold) {
            $fold = $row.fold
            $peak = [double]$row.cash - [double]$row.cash_change
        }
        $worst = [Math]::Min(([double]$row.minimum_equity / $peak - 1), [double]$row.intraday_drawdown)
        $peak = [Math]::Max($peak, [double]$row.maximum_equity)
        [void]$pnl.Points.AddXY($day, ($net / 1000))
        [void]$dd.Points.AddXY($day, ($worst * 100))
    }
    $i++
}
Save-ResearchChart $equity 'prototype_net_pnl.png'
Save-ResearchChart $drawdown 'prototype_drawdown.png'

$ic = New-ResearchChart 'IM indicator Rank IC by horizon' 'Final test. Five-minute decisions, equal-weight average of daily Rank ICs.' 'Future minutes' 'Rank IC'
$rows = Import-Csv (Join-Path $Phase3 'hypotheses.csv') | Where-Object {$_.split -eq 'test' -and $_.timeframe -eq '5'}
$quantiles = New-ResearchChart 'IM future return by indicator quintile' 'Final test. Five-minute decisions and 15-minute close-to-close returns.' 'Training-frozen quintile' 'Mean future return (bps)'
$grouped = Import-Csv (Join-Path $Phase3 'quantiles.csv') | Where-Object {
    $_.split -eq 'test' -and $_.timeframe -eq '5' -and $_.horizon -eq '15' -and $_.side -eq 'long'
}
$selected = [ordered]@{'close_vs_vwap'='VWAP deviation'; 'rsi'='RSI'; 'adx'='ADX'; 'ema_ratio'='Fast / slow EMA'}
$i = 0
foreach ($key in $selected.Keys) {
    $series = Add-ResearchSeries $ic $selected[$key] $colors[$i]
    $series.MarkerStyle = 'Circle'
    $series.MarkerSize = 8
    foreach ($row in ($rows | Where-Object indicator -EQ $key | Sort-Object {[int]$_.horizon})) {
        [void]$series.Points.AddXY([int]$row.horizon, [double]$row.rank_ic)
    }
    $series = Add-ResearchSeries $quantiles $selected[$key] $colors[$i] 'Column'
    foreach ($row in ($grouped | Where-Object indicator -EQ $key | Sort-Object {[int]$_.quantile})) {
        [void]$series.Points.AddXY([int]$row.quantile, (10000 * [double]$row.mean_return))
    }
    $i++
}
$ic.ChartAreas['plot'].AxisX.Minimum = 0
$ic.ChartAreas['plot'].AxisX.Interval = 15
$quantiles.ChartAreas['plot'].AxisX.Minimum = 0.5
$quantiles.ChartAreas['plot'].AxisX.Maximum = 5.5
for ($bucket = 1; $bucket -le 5; $bucket++) {
    [void]$quantiles.ChartAreas['plot'].AxisX.CustomLabels.Add(($bucket - 0.5), ($bucket + 0.5), "Q$bucket", 0, 'None')
}
Save-ResearchChart $ic 'indicator_rank_ic.png'
Save-ResearchChart $quantiles 'indicator_quantiles.png'
