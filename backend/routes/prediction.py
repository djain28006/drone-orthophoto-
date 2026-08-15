import os
import shutil
import uuid
from fastapi import APIRouter, UploadFile, File, HTTPException, status
from fastapi.responses import FileResponse
from backend.config import settings
from backend.services.inference_service import inference_service
from backend.schemas.prediction import PredictionResponse

router = APIRouter()

# Max file size limit: 20 MB
MAX_FILE_SIZE = 20 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg"}

@router.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_201_CREATED)
async def upload_and_predict(file: UploadFile = File(...), min_area: int = 50):
    # 1. Validate file exists and is not empty
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No file selected for upload."
        )
        
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{file_ext}'. Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
        
    # 2. Generate unique ID and save uploaded file
    pred_id = str(uuid.uuid4())
    upload_path = os.path.join(settings.UPLOAD_DIR, f"{pred_id}{file_ext}")
    
    try:
        # Read file chunks to enforce size limit
        file_size = 0
        with open(upload_path, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):  # 1MB chunks
                file_size += len(chunk)
                if file_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Uploaded file exceeds maximum limit of 20MB."
                    )
                buffer.write(chunk)
                
        if file_size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty."
            )
            
    except HTTPException:
        # Cleanup incomplete upload
        if os.path.exists(upload_path):
            os.remove(upload_path)
        raise
    except Exception as e:
        if os.path.exists(upload_path):
            os.remove(upload_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save uploaded file: {str(e)}"
        )

    # 3. Run model inference pipeline
    try:
        results = inference_service.run_prediction(upload_path, min_area)
        # Store upload path in results json or keep track of the extension
        results["upload_path"] = upload_path
        results_json_path = os.path.join(settings.OUTPUT_DIR, f"{pred_id}_results.json")
        with open(results_json_path, "w") as f:
            import json
            json.dump(results, f, indent=4)
            
        return results
        
    except FileNotFoundError as fnf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(fnf)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model inference failed: {str(e)}"
        )

@router.get("/results/{pred_id}", response_model=PredictionResponse)
def get_analysis_results(pred_id: str):
    results = inference_service.get_results(pred_id)
    if not results:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis report not found for ID: {pred_id}"
        )
    return results

@router.get("/results/{pred_id}/original")
def get_original_image(pred_id: str):
    results = inference_service.get_results(pred_id)
    if not results or "upload_path" not in results:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Original image file not found."
        )
    path = results["upload_path"]
    if not os.path.exists(path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Original image file was removed."
        )
    return FileResponse(path)

@router.get("/results/{pred_id}/mask")
def get_mask_image(pred_id: str):
    path = os.path.join(settings.OUTPUT_DIR, f"{pred_id}_mask.png")
    if not os.path.exists(path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Prediction mask file not found."
        )
    return FileResponse(path)

@router.get("/results/{pred_id}/colored")
def get_colored_mask_image(pred_id: str):
    path = os.path.join(settings.OUTPUT_DIR, f"{pred_id}_colored.png")
    if not os.path.exists(path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Colored mask file not found."
        )
    return FileResponse(path)

@router.get("/results/{pred_id}/overlay")
def get_overlay_image(pred_id: str):
    path = os.path.join(settings.OUTPUT_DIR, f"{pred_id}_overlay.png")
    if not os.path.exists(path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Overlay image file not found."
        )
    return FileResponse(path)

@router.get("/results/{pred_id}/conf")
def get_confidence_image(pred_id: str):
    path = os.path.join(settings.OUTPUT_DIR, f"{pred_id}_conf.png")
    if not os.path.exists(path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Confidence map file not found."
        )
    return FileResponse(path)
