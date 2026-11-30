from pypdf import PdfReader


def extract_chunks_from_pdf(pdf_path, chunk_size=300):
  reader = PdfReader(pdf_path)
  chunks = []

  for i, page in enumerate(reader.pages):
    page_num = i + 1
    raw_text = page.extract_text() or ""
    clean_text = " ".join(raw_text.split())

    for start in range(0, len(clean_text), chunk_size):
      part = clean_text[start : start + chunk_size].strip()
      if part:
        chunks.append({"page": page_num, "text": part})

  return chunks


def find_best_chunk(question, chunks):
  q_words = [w.lower() for w in question.split() if len(w) > 2]
  best_chunk = None
  best_score = 0

  for item in chunks:
    text_lower = item["text"].lower()
    score = sum(1 for w in q_words if w in text_lower)
    if score > best_score:
      best_score = score
      best_chunk = item

  return best_chunk if best_score > 0 else None


if __name__ == "__main__":
  sample_chunks = [
      {
          "page": 1,
          "text": (
              "Binary Tree ek hierarchical data structure hai jisme har node ke"
              " maximum 2 children hote hain."
          ),
      },
      {
          "page": 2,
          "text": (
              "Root node tree ka sabse upar ka node hota hai aur leaf nodes wo"
              " hote hain jinke children nahi hote."
          ),
      },
      {
          "page": 3,
          "text": (
              "Inorder traversal mein pehle left subtree, phir root, aur"
              " akhir mein right subtree visit hota hai."
          ),
      },
  ]

  q = input("Apna sawal likhein: ")
  match = find_best_chunk(q, sample_chunks)
  if match:
    print(f"Citation: [Page {match['page']}]")
    print("Answer Context:", match["text"])
  else:
    print("Is document mein is sawal ka match nahi mila.")
