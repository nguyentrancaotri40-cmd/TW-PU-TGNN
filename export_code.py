import os
from pathlib import Path

# Cấu hình
OUTPUT_FILE = "all_code_for_claude.txt"
INCLUDE_DIRS = ["src", "scripts", "configs", "tests", "notebooks"]
INCLUDE_FILES = ["README.md", "requirements.txt", "pytest.ini", ".gitignore", "export_code.py"]
INCLUDE_EXTS = {".py", ".yaml", ".yml", ".md", ".txt", ".ini", ".json", ".ipynb"}

# Các thư mục cần bỏ qua
EXCLUDE_DIRS = {
    ".git", ".pytest_cache", ".vscode", "checkpoints", 
    "results", "venv", "__pycache__", ".venv"
}

def should_exclude(path_obj: Path, root_path: Path) -> bool:
    """Kiểm tra xem một đường dẫn có nằm trong thư mục bị loại trừ không."""
    # 1. Loại trừ theo tên thư mục (__pycache__, venv, .git...)
    if any(part in EXCLUDE_DIRS for part in path_obj.parts):
        return True
        
    # 2. Đặc biệt: Chỉ loại trừ thư mục /data/ nằm ở GỐC dự án.
    # Không loại trừ src/data/ vì đó là code quan trọng.
    try:
        rel_parts = path_obj.relative_to(root_path).parts
        if len(rel_parts) > 0 and rel_parts[0] == "data":
            return True
    except ValueError:
        pass
        
    return False

def generate_tree(root_path):
    tree_str = "## PROJECT TREE\n"
    for root, dirs, files in os.walk(root_path):
        # Lọc bỏ các thư mục rác khỏi quá trình duyệt
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS and not (root == str(root_path) and d == "data")]
        
        level = root.replace(str(root_path), '').count(os.sep)
        indent = '│   ' * level
        tree_str += f'{indent}├── {os.path.basename(root)}/\n'
        
        subindent = '│   ' * (level + 1)
        for f in files:
            if f.endswith(tuple(INCLUDE_EXTS)) or f in INCLUDE_FILES:
                tree_str += f'{subindent}├── {f}\n'
    return tree_str

def main():
    root = Path(__file__).parent.resolve()
    output_path = root / OUTPUT_FILE
    
    lines = []
    lines.append(generate_tree(root))
    lines.append("\n\n## FILE CONTENTS\n")
    
    total_files = 0
    
    # 1. Quét các thư mục được chỉ định
    for dir_name in INCLUDE_DIRS:
        dir_path = root / dir_name
        if not dir_path.exists():
            continue
            
        for p in sorted(dir_path.rglob("*")):
            if not p.is_file():
                continue
                
            if should_exclude(p, root):
                continue
                
            if p.suffix not in INCLUDE_EXTS:
                continue
                
            rel_path = p.relative_to(root)
            lines.append(f"\n{'='*80}\n")
            lines.append(f"FILE: {rel_path}\n")
            lines.append(f"{'='*80}\n")
            try:
                content = p.read_text(encoding="utf-8")
                lines.append(content)
                total_files += 1
            except UnicodeDecodeError:
                lines.append("[BINARY FILE - SKIPPED]\n")
                
    # 2. Quét các file lẻ ở thư mục gốc
    for file_name in INCLUDE_FILES:
        p = root / file_name
        if p.exists() and p.is_file():
            lines.append(f"\n{'='*80}\n")
            lines.append(f"FILE: {file_name}\n")
            lines.append(f"{'='*80}\n")
            try:
                lines.append(p.read_text(encoding="utf-8"))
                total_files += 1
            except UnicodeDecodeError:
                lines.append("[BINARY FILE - SKIPPED]\n")

    # Ghi ra file
    output_path.write_text("\n".join(lines), encoding="utf-8")
    
    size_kb = output_path.stat().st_size / 1024
    print(f"✅ Đã gom thành công {total_files} files.")
    print(f"✅ File kết quả: {OUTPUT_FILE} ({size_kb:.2f} KB)")

if __name__ == "__main__":
    main()