import json
from pathlib import Path

def update_notebooks():
    # 1. Read the updated decode.py content
    decode_path = Path("decode.py")
    if not decode_path.exists():
        print("Error: decode.py not found in the current directory.")
        return
        
    decode_content = decode_path.read_text(encoding="utf-8")
    
    # Format the decode.py content for Jupyter Notebook's cell source list
    # The cell must start with %%writefile /kaggle/working/decode.py
    decode_lines = ["%%writefile /kaggle/working/decode.py\n"]
    for line in decode_content.splitlines():
        decode_lines.append(line + "\n")
        
    # Old and new decode call strings
    old_call = "decode_to_bundle(gen_roll, xb['track_ids'], bundle_to_tensor(zb).numpy(), x_drum=xb.get('drum'), target_profile=prof, k_scale=3.0, pitch_weight_strength=0.0, chroma_weight=0.7, tp_weight=0.8, x_roll_for_chroma=xb.get('pitched'))"
    new_call = "decode_to_bundle(gen_roll, xb['track_ids'], bundle_to_tensor(zb).numpy(), x_drum=xb.get('drum'), target_profile=prof, k_scale=4.0, pitch_weight_strength=0.0, chroma_weight=0.6, tp_weight=0.6, x_roll_for_chroma=xb.get('pitched'), beat_dependent_remap=True)"

    # 2. Update kaggle_diffusion_run_all.ipynb
    kaggle_nb_path = Path("kaggle_diffusion_run_all.ipynb")
    if kaggle_nb_path.exists():
        with open(kaggle_nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
            
        updated_cell_7 = False
        updated_calls = 0
        
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                source_str = "".join(cell["source"])
                # Update decode.py writefile cell (Cell 7)
                if "def decode_to_bundle" in source_str and "%%writefile" in source_str:
                    cell["source"] = decode_lines
                    updated_cell_7 = True
                    print(f"Updated Cell {idx} in kaggle notebook to write the new decode.py.")
                
                # Update decode call in Cell 16 or any other cell
                if old_call in source_str:
                    new_source_str = source_str.replace(old_call, new_call)
                    # Split back to lines ending with \n
                    cell["source"] = [line + "\n" for line in new_source_str.splitlines()]
                    # Remove trailing newline from the last element if it was split
                    if cell["source"] and cell["source"][-1].endswith("\n\n"):
                        cell["source"][-1] = cell["source"][-1][:-1]
                    updated_calls += 1
                    print(f"Updated decode_to_bundle call in Cell {idx} in kaggle notebook.")
                    
        with open(kaggle_nb_path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1)
        print(f"kaggle notebook saved. (Cell 7 updated: {updated_cell_7}, calls updated: {updated_calls})")
    else:
        print("Warning: kaggle_diffusion_run_all.ipynb not found.")

    # 3. Update local_diffusion_run_all.ipynb
    local_nb_path = Path("local_diffusion_run_all.ipynb")
    if local_nb_path.exists():
        with open(local_nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
            
        updated_calls = 0
        
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                source_str = "".join(cell["source"])
                # Update decode calls
                if old_call in source_str:
                    new_source_str = source_str.replace(old_call, new_call)
                    cell["source"] = [line + "\n" for line in new_source_str.splitlines()]
                    if cell["source"] and cell["source"][-1].endswith("\n\n"):
                        cell["source"][-1] = cell["source"][-1][:-1]
                    updated_calls += 1
                    print(f"Updated decode_to_bundle call in Cell {idx} in local notebook.")
                    
        with open(local_nb_path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1)
        print(f"local notebook saved. (calls updated: {updated_calls})")
    else:
        print("Warning: local_diffusion_run_all.ipynb not found.")

if __name__ == "__main__":
    update_notebooks()
