import { useEffect, useRef, useState } from "react";

const API_ENDPOINT = "/api/upload";

function CameraUpload() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);

  const [streamActive, setStreamActive] = useState(false);
  const [capturedDataUrl, setCapturedDataUrl] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    startCamera();
    return () => {
      stopCamera();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const startCamera = async () => {
    try {
      setError(null);
      if (
        !navigator.mediaDevices ||
        typeof navigator.mediaDevices.getUserMedia !== "function"
      ) {
        setError(
          "Camera API not available in this browser. Please try a different browser."
        );
        return;
      }
      let stream;
      try {
        // Strongly prefer the back camera on phones.
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { exact: "environment" },
          },
          audio: false,
        });
      } catch (_exactBackCameraError) {
        // Some browsers do not support exact facingMode. Try an ideal hint.
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            video: {
              facingMode: { ideal: "environment" },
            },
            audio: false,
          });
        } catch (_idealBackCameraError) {
          // Try selecting back camera by device label when available.
          try {
            const devices = await navigator.mediaDevices.enumerateDevices();
            const backCamera = devices.find(
              (device) =>
                device.kind === "videoinput" &&
                /back|rear|environment|trasera|posterior/i.test(device.label)
            );

            if (backCamera?.deviceId) {
              stream = await navigator.mediaDevices.getUserMedia({
                video: {
                  deviceId: { exact: backCamera.deviceId },
                },
                audio: false,
              });
            } else {
              throw new Error("Back camera not identified by label");
            }
          } catch (_byLabelError) {
            // Final fallback for desktop webcams.
            stream = await navigator.mediaDevices.getUserMedia({
              video: true,
              audio: false,
            });
          }
        }
      }
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        setStreamActive(true);
      }
    } catch (err) {
      console.error("Error accessing camera:", err);
      if (err && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")) {
        setError(
          "Camera permission was denied. Please allow camera access for this site and refresh the page."
        );
      } else {
        setError(
          "Unable to access camera. Please ensure camera permissions are allowed for this site and try again."
        );
      }
    }
  };

  const stopCamera = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      const tracks = videoRef.current.srcObject.getTracks();
      tracks.forEach((track) => track.stop());
      videoRef.current.srcObject = null;
    }
    setStreamActive(false);
  };

  const handleCapture = () => {
    if (!streamActive) {
      // First tap will request camera permission
      startCamera();
      return;
    }
    if (!videoRef.current || !canvasRef.current) return;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const width = video.videoWidth || 640;
    const height = video.videoHeight || 480;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, width, height);
    const dataUrl = canvas.toDataURL("image/jpeg", 0.9);
    setCapturedDataUrl(dataUrl);
    setResult(null);
    setError(null);
  };

  const handleUpload = async () => {
    if (!capturedDataUrl) return;

    try {
      setUploading(true);
      setUploadProgress(0);
      setError(null);
      setResult(null);

      const blob = await (await fetch(capturedDataUrl)).blob();
      const file = new File([blob], "capture.jpg", { type: "image/jpeg" });

      const formData = new FormData();
      formData.append("file", file);

      await uploadWithProgress(formData);
    } catch (err) {
      console.error("Upload error:", err);
      setError("Upload failed. Please try again.");
    } finally {
      setUploading(false);
    }
  };

  const uploadWithProgress = (formData) =>
    new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", API_ENDPOINT, true);

      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable) {
          const percent = Math.round((event.loaded / event.total) * 100);
          setUploadProgress(percent);
        }
      };

      xhr.onreadystatechange = () => {
        if (xhr.readyState === 4) {
          if (xhr.status >= 200 && xhr.status < 300) {
            try {
              const json = JSON.parse(xhr.responseText);
              setResult(json);
              resolve(json);
            } catch (parseError) {
              reject(parseError);
            }
          } else {
            reject(new Error(`Upload failed with status ${xhr.status}`));
          }
        }
      };

      xhr.onerror = () => reject(new Error("Network error during upload"));

      xhr.send(formData);
    });

  return (
    <section className="camera-section">
      <div className="camera-container">
        <div className="video-wrapper">
          <video
            ref={videoRef}
            className="camera-video"
            playsInline
            muted
            autoPlay
          />
          {!streamActive && (
            <div className="overlay-message">
              <p>Camera is initializing. If it does not start, tap "Capture Photo".</p>
            </div>
          )}
        </div>

        <canvas ref={canvasRef} className="hidden-canvas" />

        {capturedDataUrl && (
          <div className="preview-wrapper">
            <h2>Captured Preview</h2>
            <img
              src={capturedDataUrl}
              alt="Captured preview"
              className="preview-image"
            />
          </div>
        )}

        <div className="controls">
          <button type="button" onClick={handleCapture} className="btn primary">
            Capture Photo
          </button>
          <button
            type="button"
            onClick={handleUpload}
            className="btn secondary"
            disabled={!capturedDataUrl || uploading}
          >
            {uploading ? "Uploading..." : "Upload"}
          </button>
        </div>

        {uploading && (
          <div className="progress-wrapper">
            <div className="progress-bar">
              <div
                className="progress-fill"
                style={{ width: `${uploadProgress}%` }}
              />
            </div>
            <span className="progress-label">{uploadProgress}%</span>
          </div>
        )}

        {result && (
          <div className="result-card">
            <h2>Upload Result</h2>
            <p>
              <strong>Filename:</strong> {result.filename}
            </p>
            <p>
              <strong>Width:</strong> {result.width}px
            </p>
            <p>
              <strong>Height:</strong> {result.height}px
            </p>
            {result.detail && <p>{result.detail}</p>}
          </div>
        )}

        {error && (
          <div className="error-message">
            <p>{error}</p>
          </div>
        )}
      </div>
    </section>
  );
}

export default CameraUpload;

