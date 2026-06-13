import subprocess
import atexit
import sys

def main():
    print("=======================================")
    print("Starting RealtyAI Platform...")
    print("=======================================")
    
    print("[*] Starting Backend (Uvicorn/FastAPI)")
    backend_proc = subprocess.Popen(
        [r".\venv\Scripts\python.exe", "-m", "uvicorn", "main:app", "--reload"]
    )
    
    print("[*] Starting Frontend (Vite/React)")
    frontend_proc = subprocess.Popen(
        ["npm", "run", "dev"], 
        cwd="frontend",
        shell=True
    )
    
    def cleanup():
        print("\nShutting down Platform...")
        backend_proc.terminate()
        frontend_proc.terminate()
        try:
            backend_proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            backend_proc.kill()
        try:
            frontend_proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            frontend_proc.kill()
        print("Shutdown complete.")
    
    atexit.register(cleanup)
    
    try:
        # Wait indefinitely until manually interrupted
        backend_proc.wait()
        frontend_proc.wait()
    except KeyboardInterrupt:
        # cleanup happens automatically due to atexit
        sys.exit(0)

if __name__ == "__main__":
    main()
