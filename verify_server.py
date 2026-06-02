import subprocess
import time
import urllib.request
import json
import sys

def test_endpoints():
    print("Starting visualizer verification tests...")
    
    # 1. Start server as a background subprocess
    # Run Uvicorn directly from python
    server_process = subprocess.Popen(
        [sys.executable, "server.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    # Allow 3 seconds for the server to spin up
    print("Waiting 3 seconds for FastAPI and Uvicorn to start...")
    time.sleep(3)
    
    # Check if the process is still running
    if server_process.poll() is not None:
        stdout, stderr = server_process.communicate()
        print("Error: Server failed to start!", file=sys.stderr)
        print(f"Stdout:\n{stdout}", file=sys.stderr)
        print(f"Stderr:\n{stderr}", file=sys.stderr)
        sys.exit(1)
        
    try:
        # 2. Test /health endpoint
        print("1. Calling /health...")
        req = urllib.request.Request("http://127.0.0.1:8000/health", method="GET")
        with urllib.request.urlopen(req, timeout=10) as res:
            data = json.loads(res.read().decode())
            print(f"   ✓ Health Response: {data}")
            assert data["status"] == "ok"
            
        # 3. Test /analyze endpoint (Qwen model)
        print("2. Calling /analyze (Qwen - first load takes time)...")
        payload = json.dumps({
            "text": "The quick brown fox",
            "model_type": "qwen",
            "layer_idx": 0
        }).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:8000/analyze",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=60) as res:
            data = json.loads(res.read().decode())
            print("   ✓ Analyze Response Success!")
            print(f"   ✓ Tokens: {data['tokens']}")
            print(f"   ✓ Attentions dimensions: {len(data['attentions'])} heads, {len(data['attentions'][0])}x{len(data['attentions'][0][0])} shape")
            assert "tokens" in data
            assert "attentions" in data
            assert len(data["tokens"]) > 0
            
        # 4. Test /analyze endpoint (Custom MHA)
        print("3. Calling /analyze (Custom MHA)...")
        payload = json.dumps({
            "text": "The quick brown fox",
            "model_type": "custom",
            "layer_idx": 0
        }).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:8000/analyze",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=15) as res:
            data = json.loads(res.read().decode())
            print("   ✓ Custom MHA Response Success!")
            assert data["model_type"] == "custom"
            
        # 5. Test /branch endpoint (Stretch goal next-token tree)
        print("4. Calling /branch...")
        payload = json.dumps({
            "text": "The quick brown fox",
            "temperature": 1.0,
            "top_k": 50,
            "top_p": 0.9
        }).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:8000/branch",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=15) as res:
            data = json.loads(res.read().decode())
            print("   ✓ Branch Response Success!")
            print(f"   ✓ Candidates: {[c['token'] for c in data['candidates']]}")
            assert "candidates" in data
            assert len(data["candidates"]) == 5
            
        print("\nALL VERIFICATION TESTS COMPLETED SUCCESSFULLY! ✓")
        
    except Exception as e:
        print(f"✗ Verification Test Failed: {e}", file=sys.stderr)
        server_process.terminate()
        sys.exit(1)
        
    finally:
        # Terminate server process safely
        server_process.terminate()
        server_process.wait()
        print("Server shutdown completed.")

if __name__ == "__main__":
    test_endpoints()
