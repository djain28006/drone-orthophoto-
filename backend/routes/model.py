from fastapi import APIRouter
from backend.config import settings
from backend.schemas.model import ModelInfoResponse

router = APIRouter()

@router.get("/model", response_model=ModelInfoResponse)
def get_model_info():
    m = settings.OFFICIAL_METRICS
    return {
        "name": "DrishtiAI Drone Semantic Segmenter",
        "classes": settings.CLASS_NAMES,
        "resolution": 384,
        "best_epoch": m["best_epoch"],
        "mIoU": m["best_mIoU"],
        "mean_dice": m["mean_dice"],
        "pixel_accuracy": m["pixel_accuracy"],
        "class_wise": m["class_wise"],
        "backbone": "ResNet-50",
        "training_dataset_size": 7536,
        "validation_dataset_size": 1062
    }

@router.get("/reports/plots/{filename}")
def get_plot_file(filename: str):
    import os
    from fastapi.responses import FileResponse
    from fastapi import HTTPException
    
    # Path to the PPT graphs folder
    plots_dir = os.path.join(settings.RESULTS_DIR, "ppt_graphs")
    path = os.path.join(plots_dir, filename)
    
    if not os.path.exists(path):
        raise HTTPException(
            status_code=404,
            detail=f"Report plot file '{filename}' not found."
        )
    return FileResponse(path)
