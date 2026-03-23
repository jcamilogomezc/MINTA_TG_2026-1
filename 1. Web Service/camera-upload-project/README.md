# Camera Upload Project

React + Vite frontend and FastAPI backend, fully Dockerized. The app lets you capture a photo from your device camera, upload it, and returns the image dimensions.

## Project structure

- **docker-compose.yml**: Orchestrates frontend and backend containers, binds upload volume.
- **frontend/**: React + Vite SPA, built into static assets and served by Nginx.
- **backend/**: FastAPI service exposing `/upload` and `/docs`.
- **volumes/uploads/**: Host-mounted directory where uploaded files are persisted.

## Requirements

- Docker
- Docker Compose

## Running the application

From the `camera-upload-project` directory:

```bash
docker compose up --build
```

This will:

- Build and start the **backend** at `http://localhost:8000`
- Build and start the **frontend** served by Nginx at `http://localhost:3000`
- Mount `./volumes/uploads` into the backend container at `/app/static/uploads`

## Using the app

1. On your development machine, open `http://localhost:3000` to confirm it runs.
2. To use your phone on the same Wi‑Fi network:
   - Find your computer's local IP address (for example `192.168.1.10`).
   - On your phone's browser, open `http://192.168.1.10:3000`.
3. When the page loads:
   - Grant camera permission when prompted.
   - Tap **Capture Photo** to freeze a frame from the live camera.
   - Tap **Upload** to send the captured image to the backend.
   - The response card will show the image `width` and `height` in pixels.

Uploaded image files are stored under `volumes/uploads` on the host.

## API

- `POST /upload`  
  Multipart form field: `file` (image).  
  Response JSON:

  ```json
  {
    "filename": "capture.jpg",
    "width": 1920,
    "height": 1080,
    "detail": "Image uploaded successfully."
  }
  ```

- `GET /docs`  
  Auto-generated Swagger UI provided by FastAPI.

