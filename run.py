"""Start the app: python run.py  (opens http://localhost:8000)"""
import threading, webbrowser
import uvicorn

if __name__ == "__main__":
    threading.Timer(1.5, lambda: webbrowser.open("http://localhost:8000")).start()
    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000)
