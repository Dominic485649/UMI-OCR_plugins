param([Parameter(Mandatory)][string]$Stage)
python "$PSScriptRoot/../../tools/build_portable.py" ppocr $Stage
exit $LASTEXITCODE
