import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status

from ..auth import require_api_key
from ..schemas import ErrorResponse, FailedPhoto, ObjectPrediction, PredictResponse
from ..settings import get_settings

logger = logging.getLogger(__name__)
router = APIRouter()

_ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif", "image/bmp"}
_MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


def _read_file(upload: UploadFile | None) -> tuple[str, bytes] | None:
    """Проверяет тип файла по content-type."""
    if upload is None or not upload.filename:
        return None
    ct = upload.content_type or ""
    if ct and ct not in _ALLOWED_CONTENT_TYPES:
        return None
    return upload.filename, b""


@router.post(
    "/predict/upload",
    response_model=PredictResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        422: {"description": "Validation error"},
        503: {"model": ErrorResponse},
    },
    tags=["Prediction"],
    summary="Классифицировать товары — загрузить фото с компьютера",
    description=(
        "Принимает текст объявления и фотографии загруженные с компьютера.\n\n"
        "Заполните поле **post_id**, поле **text**, затем выберите фото через кнопки ниже.\n\n"
        "Поддерживаемые форматы: JPEG, PNG, WebP. Максимальный размер файла: 10 МБ."
    ),
)
async def predict_upload(
    request: Request,
    post_id: str = Form(
        ...,
        min_length=1,
        max_length=256,
        description="Идентификатор объявления, например: post-001",
    ),
    text: str | None = Form(
        None,
        max_length=10_000,
        description="Текст объявления (необязательно, но рекомендуется)",
    ),
    photo_1: UploadFile | None = File(None, description="Первое фото"),
    photo_2: UploadFile | None = File(None, description="Второе фото"),
    photo_3: UploadFile | None = File(None, description="Третье фото"),
    _: str = Depends(require_api_key),
) -> PredictResponse:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Модели не загружены. Проверьте логи сервера.",
        )

    has_text = bool(text and text.strip())
    uploads = [(f"photo_{i+1}", f) for i, f in enumerate([photo_1, photo_2, photo_3]) if f and f.filename]

    if not has_text and not uploads:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Укажите текст объявления или загрузите хотя бы одно фото.",
        )

    settings = get_settings()

    images: dict[str, bytes] = {}
    failed_photos = []

    for photo_id, upload in uploads:
        ct = upload.content_type or ""
        if ct and ct not in _ALLOWED_CONTENT_TYPES:
            failed_photos.append({
                "photo_id": photo_id,
                "reason": f"Неподдерживаемый тип файла: {ct}. Используйте JPEG или PNG.",
            })
            continue
        try:
            data = await upload.read()
            if not data:
                failed_photos.append({"photo_id": photo_id, "reason": "Файл пустой."})
                continue
            if len(data) > _MAX_FILE_SIZE:
                failed_photos.append({
                    "photo_id": photo_id,
                    "reason": f"Файл слишком большой ({len(data) // 1024} КБ). Максимум 10 МБ.",
                })
                continue
            images[photo_id] = data
        except Exception as exc:
            logger.warning("Ошибка чтения файла %s: %s", photo_id, exc)
            failed_photos.append({"photo_id": photo_id, "reason": f"Ошибка чтения: {exc}"})

    try:
        result = predictor.predict_with_bytes(
            post_id=post_id,
            text=text,
            images=images,
            confidence_threshold=settings.image_confidence_threshold,
        )
    except Exception as exc:
        logger.exception("Ошибка предсказания для поста %s", post_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка классификации: {exc}",
        ) from exc

    all_failed = failed_photos + result.get("failed_photos", [])
    predictions = [ObjectPrediction(**p) for p in result["predictions"]]

    return PredictResponse(
        post_id=result["post_id"],
        predictions=predictions,
        failed_photos=[FailedPhoto(**f) for f in all_failed],
        processing_time_ms=result["processing_time_ms"],
    )
