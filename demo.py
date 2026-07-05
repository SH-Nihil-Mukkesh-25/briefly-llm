#!/usr/bin/env python3
"""
Briefly-LLM Interactive CLI Demo Orchestrator
==============================================
A user-friendly command-line interface to demonstrate all the stages of the Briefly-LLM
research pipeline: news ingestion, temporal graph construction, GNN link prediction, 
local hybrid vector + graph retrieval, and Gemini GraphRAG queries.
"""

import os
import sys
import subprocess
import json

# Ensure python knows how to run with UTF-8 on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# ANSI color codes for visual formatting
GREEN = "\033[92m"
BLUE = "\033[94m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
RESET = "\033[0m"

def print_header(title: str):
    print(f"\n{BLUE}{BOLD}" + "=" * 70 + RESET)
    print(f"{BLUE}{BOLD}  {title}{RESET}")
    print(f"{BLUE}{BOLD}" + "=" * 70 + RESET)

def print_success(msg: str):
    print(f"{GREEN}✔ {msg}{RESET}")

def print_warning(msg: str):
    print(f"{YELLOW}⚠ {msg}{RESET}")

def print_error(msg: str):
    print(f"{RED}✘ {msg}{RESET}")

def run_command(command: list[str], description: str) -> bool:
    print(f"\n{BOLD}Running: {' '.join(command)} ({description}){RESET}...")
    try:
        # We reuse the active virtual environment's python interpreter
        python_exe = sys.executable
        if command[0] == "python":
            cmd = [python_exe] + command[1:]
        else:
            cmd = command
            
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, encoding="utf-8")
        
        # Stream the output to the console in real-time
        if process.stdout:
            for line in process.stdout:
                print(line, end="")
                
        process.wait()
        if process.returncode == 0:
            print_success(f"{description} completed successfully.")
            return True
        else:
            print_error(f"{description} failed with exit code {process.returncode}.")
            return False
    except Exception as e:
        print_error(f"Failed to execute command: {e}")
        return False

def show_local_retrieval():
    print_header("Local Hybrid Retrieval Demo (No LLM / API Key required)")
    
    graph_path = "outputs/nx_temporal_event_graph.json"
    if not os.path.exists(graph_path):
        print_error(f"Temporal graph file '{graph_path}' not found.")
        print_warning("Please run Step 2 (Build Graph) first.")
        return
        
    query = input(f"\n{BOLD}Enter a search query (e.g. 'What events followed the earthquake?'): {RESET}").strip()
    if not query:
        query = "What events followed the earthquake?"
        print(f"Using default query: '{query}'")
        
    print(f"\nInitializing Local Graph Retriever and embedding query using MiniLM...")
    try:
        # Import dynamically since retriever loads models
        from llm_rag.retriever import TemporalGraphRetriever
        retriever = TemporalGraphRetriever(graph_json_path=graph_path)
        subgraph = retriever.search(query, top_k_seeds=5, hop_depth=2)
        
        print(f"\n{GREEN}{BOLD}Retrieval Results:{RESET}")
        print(f"• Seed + BFS Graph Expansion: {subgraph.number_of_nodes()} nodes, {subgraph.number_of_edges()} edges")
        
        event_nodes = retriever.get_event_nodes(subgraph)
        entity_nodes = retriever.get_entity_nodes(subgraph)
        
        print(f"\n{BOLD}Retrieved Entities ({len(entity_nodes)}):{RESET}")
        entities_by_type = {}
        for ent in entity_nodes:
            etype = ent.get("node_type", "Entity")
            entities_by_type.setdefault(etype, []).append(ent.get("node_id"))
        for etype, ids in entities_by_type.items():
            print(f"  - {etype}: {', '.join(ids)}")
            
        print(f"\n{BOLD}Retrieved Event Timeline (Chronologically Sorted):{RESET}")
        for idx, ev in enumerate(event_nodes, 1):
            time_str = ev.get("time_iso", "Unknown time")
            summary = ev.get("summary", "No summary available")
            trigger = ev.get("trigger", "N/A")
            etype = ev.get("event_type", "N/A")
            print(f"\n  [{idx}] {YELLOW}{time_str}{RESET} | Type: {BOLD}{etype}{RESET} (Trigger: {trigger})")
            print(f"      Summary: {summary}")
            
    except Exception as e:
        print_error(f"Error during retrieval: {e}")

def run_gemini_query():
    print_header("Gemini GraphRAG Query")
    print_warning("This step sends the retrieved temporal context to Gemini.")
    print("It requires a valid GEMINI_API_KEY environment variable or a config in .env.")
    
    # Check key in environment or .env
    key_found = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key_found and os.path.exists(".env"):
        with open(".env", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith("GEMINI_API_KEY=") or line.strip().startswith("GOOGLE_API_KEY="):
                    key_found = line.split("=")[1].strip()
                    break
                    
    if not key_found:
        print_error("No Gemini API key detected in .env or environment!")
        print("Please obtain an API key from Google AI Studio: https://aistudio.google.com/")
        print("Then add it to your .env file as: GEMINI_API_KEY=your_api_key")
        return
        
    query = input(f"\n{BOLD}Enter query for Gemini RAG (e.g. 'Describe the timeline of earthquakes'): {RESET}").strip()
    if not query:
        query = "What happened after the earthquake in Canada?"
        print(f"Using default query: '{query}'")
        
    run_command(["python", "run_rag_pipeline.py", "--query", query, "--verbose"], "Gemini GraphRAG query")

def main():
    while True:
        print_header("Briefly-LLM Research Pipeline Demo Menu")
        print(f"{BOLD}1.{RESET} Run Test Suite (Verify components & local models)")
        print(f"{BOLD}2.{RESET} Run Ingestion & SLM Pipeline (GDELT ingestion, clean, NER, NLP extractions)")
        print(f"{BOLD}3.{RESET} Build Temporal Event Graph (NetworkX constructor)")
        print(f"{BOLD}4.{RESET} Build Graph & Train BEFORE/AFTER Link Predictor GNN")
        print(f"{BOLD}5.{RESET} Perform Local Search & Subgraph Retrieval (Vector + BFS)")
        print(f"{BOLD}6.{RESET} Run Gemini GraphRAG query (Requires API Key)")
        print(f"{BOLD}7.{RESET} Exit")
        
        choice = input(f"\n{BOLD}Select an option (1-7): {RESET}").strip()
        
        if choice == "1":
            run_command(["python", "tests/test_all_modules.py"], "Component Verification Tests")
        elif choice == "2":
            force = input("Force rebuild processed dataset (y/N)? ").strip().lower() == "y"
            cmd = ["python", "run_full_pipeline.py"]
            if force:
                cmd.append("--force_rebuild_processed")
            run_command(cmd, "Event Extraction Pipeline")
        elif choice == "3":
            run_command(["python", "temporal_graph/run_graph_pipeline.py"], "Graph Builder Pipeline")
        elif choice == "4":
            run_command(["python", "temporal_graph/run_graph_pipeline.py", "--train_gnn", "--gnn_epochs", "50"], "GNN Link Prediction Training")
        elif choice == "5":
            show_local_retrieval()
        elif choice == "6":
            run_gemini_query()
        elif choice == "7":
            print("\nExiting Briefly-LLM Demo. Goodbye!\n")
            break
        else:
            print_error("Invalid choice. Please enter a number between 1 and 7.")
            
        input(f"\n{BLUE}Press Enter to return to menu...{RESET}")

if __name__ == "__main__":
    main()
