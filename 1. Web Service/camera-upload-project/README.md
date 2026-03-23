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

## Mobile HTTPS via ngrok

Use ngrok to expose your local HTTP service (frontend or backend) over a public HTTPS URL. Your app still runs plain HTTP in Docker; ngrok handles TLS termination.

### Prerequisites

- ngrok account and CLI installed: [https://ngrok.com/download](https://ngrok.com/download)
- ngrok auth token from the ngrok dashboard

### Configure token

1. In `camera-upload-project`, copy `.env.example` to `.env`.
2. Edit `.env` and set:

```bash
NGROK_AUTHTOKEN=your_real_token
NGROK_PORT=3000
```

`NGROK_PORT=3000` exposes the frontend. Set `8000` if you want the backend API tunnel instead.

### Start local stack + HTTPS tunnel

1. Start your app locally (HTTP only):

```bash
docker compose up --build
```

2. In another terminal, start ngrok tunnel:

```bash
./dev-tunnel.sh
```

On Windows PowerShell:

```powershell
.\dev-tunnel.ps1
```

Optional custom port:

```bash
./dev-tunnel.sh 3000
```

Windows PowerShell with custom port:

```powershell
.\dev-tunnel.ps1 -Port 3000
```

You can still run ngrok directly if preferred:

```bash
ngrok http 3000
```

### Open from phone (any network)

1. Copy the HTTPS URL printed by `dev-tunnel.sh` (for example `https://abc123.ngrok-free.app`).
2. Open it on your phone browser.
3. Use the app normally; requests to `/api` are proxied by the frontend container to the backend container.

### Notes

- No frontend/backend TLS config is needed; services remain on local HTTP.
- `API_ENDPOINT` uses relative path (`/api/upload`), so no hard-coded hostname/protocol breaks through ngrok.
- Backend CORS is enabled (`allow_origins=["*"]`), so requests from ngrok domain are accepted.

