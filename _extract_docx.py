import os, zipfile, re, traceback

out_dir = r"C:\amttp\_doc_extract"
os.makedirs(out_dir, exist_ok=True)

docx_files = [
    r"C:\Users\Administrator\Downloads\CBG_Theorems_Proofs_Ablations.docx",
    r"C:\Users\Administrator\Downloads\CDCT_Theory_Summary.docx",
]

# Also scan Downloads for CDCT/CBG names
dl = r"C:\Users\Administrator\Downloads"
print("SCAN")
for name in os.listdir(dl):
    low = name.lower()
    if any(k in low for k in ("cbg", "cdct", "ext7", "controlinverse", "theorem", "theory_summary")):
        p = os.path.join(dl, name)
        try:
            print(name, os.path.getsize(p))
        except Exception as e:
            print(name, e)

for path in docx_files:
    print("\nDOCX", path, "exists", os.path.exists(path))
    if not os.path.exists(path):
        continue
    try:
        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml").decode("utf-8", errors="ignore")
        text = re.sub(r"<w:tab[^/]*/>", "\t", xml)
        text = re.sub(r"</w:p>", "\n", text)
        text = re.sub(r"<[^>]+>", "", text)
        text = re.sub(r"&amp;", "&", text)
        text = re.sub(r"&lt;", "<", text)
        text = re.sub(r"&gt;", ">", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        out = os.path.join(out_dir, os.path.basename(path) + ".txt")
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)
        print("WROTE", out, "chars", len(text))
    except Exception:
        traceback.print_exc()
