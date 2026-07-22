from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager

from config import ASSETS_DIR, OMNISCRIBBLE_PROCESSED_DIR, OUTPUT_DIR
from routers import views, data, pipeline, animate

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield

app = FastAPI(title="OmniScribble Backend", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

OMNISCRIBBLE_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/omniscribble_processed",
          StaticFiles(directory=str(OMNISCRIBBLE_PROCESSED_DIR)),
          name="omniscribble_processed")
app.mount("/assets",
          StaticFiles(directory=str(ASSETS_DIR)),
          name="assets")
app.mount("/static/processed",
          StaticFiles(directory=str(OMNISCRIBBLE_PROCESSED_DIR)),
          name="processed_static")
app.mount("/output", StaticFiles(directory=str(OUTPUT_DIR)), name="output")

app.include_router(views.router)
app.include_router(data.router)
app.include_router(pipeline.router)
app.include_router(animate.router)
