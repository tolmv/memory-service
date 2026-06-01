"""POST /turns — write a completed conversation turn (persist + extract, sync)."""

from fastapi import APIRouter, Depends, HTTPException, status

from src.auth import require_auth
from src.schemas import TurnRequest, TurnResponse
from src.services.ingest import ingest_turn

router = APIRouter(tags=["turns"])


@router.post(
    "/turns",
    response_model=TurnResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_auth)],
)
async def create_turn(payload: TurnRequest) -> TurnResponse:
    if not payload.messages:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="messages must not be empty",
        )
    turn_id = await ingest_turn(payload)
    return TurnResponse(id=turn_id)
