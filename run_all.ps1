python run_pipeline.py
Get-ChildItem -Path "artifacts_output" -Recurse | Select-Object FullName
kubectl get pods -n kubeflow | Select-String "katib|ui|NAME"
