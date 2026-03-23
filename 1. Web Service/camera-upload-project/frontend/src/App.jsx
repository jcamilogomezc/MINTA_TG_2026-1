import CameraUpload from "./components/CameraUpload.jsx";

function App() {
  return (
    <div className="app-root">
      <header className="app-header">
        <h1>Camera Upload Demo</h1>
        <p>Take a photo with your device camera and upload it to see its dimensions.</p>
      </header>
      <main className="app-main">
        <CameraUpload />
      </main>
      <footer className="app-footer">
        <span>FastAPI + React + Docker</span>
      </footer>
    </div>
  );
}

export default App;

