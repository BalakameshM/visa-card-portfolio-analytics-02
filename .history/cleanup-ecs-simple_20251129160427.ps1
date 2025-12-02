# ================================
# HARD DELETE: ALL ECS SERVICES, CLUSTERS, TASK DEFS
# Region: ap-south-1
# ================================

$Region = "ap-south-1"
$DryRun = $false   # set $true to only print commands

Write-Host "Region: $Region"
Write-Host "DryRun: $DryRun"
Write-Host "`n[STEP 1] Deleting ECS services & clusters..." -ForegroundColor Cyan

# -------- 1) Services + clusters --------
$clusterArns = (aws ecs list-clusters --region $Region | ConvertFrom-Json).clusterArns

foreach ($clusterArn in $clusterArns) {

    $clusterName = $clusterArn.Split("/")[-1]
    Write-Host "`nProcessing cluster: $clusterName" -ForegroundColor Green

    $serviceArns = (aws ecs list-services --cluster $clusterName --region $Region | ConvertFrom-Json).serviceArns

    foreach ($serviceArn in $serviceArns) {
        $serviceName = $serviceArn.Split("/")[-1]
        Write-Host "  Service: $serviceName"

        $cmd1 = "ecs update-service --cluster $clusterName --service $serviceName --desired-count 0 --region $Region"
        $cmd2 = "ecs delete-service --cluster $clusterName --service $serviceName --force --region $Region"

        if ($DryRun) {
            Write-Host "[DRY-RUN] aws $cmd1"
            Write-Host "[DRY-RUN] aws $cmd2"
        } else {
            aws ecs update-service --cluster $clusterName --service $serviceName --desired-count 0 --region $Region
            aws ecs delete-service --cluster $clusterName --service $serviceName --force --region $Region
        }
    }

    # delete cluster
    $cmdCluster = "ecs delete-cluster --cluster $clusterName --region $Region"
    if ($DryRun) {
        Write-Host "[DRY-RUN] aws $cmdCluster"
    } else {
        aws ecs delete-cluster --cluster $clusterName --region $Region
    }
}

# -------- 2) Task definitions --------
Write-Host "`n[STEP 2] Deregistering task definitions..." -ForegroundColor Cyan

$taskDefArns = (aws ecs list-task-definitions --region $Region | ConvertFrom-Json).taskDefinitionArns

foreach ($tdArn in $taskDefArns) {
    Write-Host "Deregistering: $tdArn"
    $cmdTd = "ecs deregister-task-definition --task-definition $tdArn --region $Region"

    if ($DryRun) {
        Write-Host "[DRY-RUN] aws $cmdTd"
    } else {
        aws ecs deregister-task-definition --task-definition $tdArn --region $Region
    }
}

Write-Host "`nECS cleanup completed (or simulated if DryRun = $true)." -ForegroundColor Yellow
