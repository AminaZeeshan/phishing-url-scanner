Set-Location $PSScriptRoot
& .\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "src"
python -m pytest
python .\src\prepare_data.py --input .\data\raw\PhiUSIIL_Phishing_URL_Dataset.csv --url-col URL --label-col label --out-dir .\handoff
