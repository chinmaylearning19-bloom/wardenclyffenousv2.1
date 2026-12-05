from wardenclyffe.llm.interface import WardenclyffeLLM
import json

def main():
    llm = WardenclyffeLLM()
    print("Executing create_scene...")
    res = llm.execute_tool("create_scene", {"preset": "kepler"})
    print(res)
    
    print("\nExecuting simulate...")
    llm.execute_tool("simulate", {"n_steps": 50})
    
    print("\nExecuting explain...")
    explain = llm.execute_tool("explain", {})
    print(explain["explanation"])

if __name__ == "__main__":
    main()
