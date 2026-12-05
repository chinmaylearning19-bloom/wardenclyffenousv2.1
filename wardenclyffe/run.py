import uvicorn
import sys

def main():
    print("=======================================")
    print("      ⚡ WARDENCLYFFE v2 ⚡            ")
    print(" Energy-Adaptive Physics Engine        ")
    print("=======================================")
    print("Starting server on http://localhost:8746")
    uvicorn.run("wardenclyffe.server:app", host="0.0.0.0", port=8746, log_level="info")

if __name__ == "__main__":
    main()
