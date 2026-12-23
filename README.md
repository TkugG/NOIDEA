# Thai Text Clustering with K-Means and TF-IDF

โค้ดสำหรับทดลองจัดกลุ่มข้อความภาษาไทยด้วย **TF-IDF + K-Means** ตามบทความ:

> โยธณัฐ บุญโญ. (2568). การจัดกลุ่มข้อความภาษาไทยด้วย K-Means และ TF-IDF ในไพทอนสำหรับการประยุกต์ทางการศึกษา (*Thai Text Clustering with K-Means and TF-IDF in Python for Educational Applications*). *วารสารวิธีวิทยาการวิจัย*, 38(1), 69–90.

---

## สิ่งที่แก้ไขเพิ่มเติมจากโค้ดในบทความ

1. เพิ่ม `import` ที่ตกหล่น ได้แก่ `List`, `Dict` จาก `typing`, ฟังก์ชันจาก `pythainlp` (`thai_stopwords`, `word_tokenize`, `normalize`) และ `WordCloud`
2. เพิ่มเมธอด `plot_2d_scatter()` ด้วย `TruncatedSVD` (ในบทความเรียกใช้แต่ตกโค้ดส่วนนี้ไป)
3. เปลี่ยนจากการอัปโหลดผ่าน Google Colab (`files.upload()`) มาเป็นรันบนเครื่องตัวเองด้วยไฟล์ CSV และพารามิเตอร์ผ่าน Command Line
4. ทำให้ส่วนสร้าง Word Cloud ไม่พังหากยังไม่ได้ระบุไฟล์ฟอนต์ภาษาไทย (`.ttf`) และบันทึกผลลัพธ์เป็นไฟล์รูปภาพ + CSV ในโฟลเดอร์ `outputs/`

---

## โครงสร้างไฟล์

```text
.
├── thai_text_clustering.py   # คลาส ThaiTextClustering และโค้ดสำหรับรันจาก CLI
├── data.csv                  # ข้อมูลตัวอย่างภาษาไทย 30 ข้อความ (คอลัมน์ news) สำหรับทดสอบ
├── requirements.txt          # ไลบรารีที่ต้องติดตั้ง
└── README.md
```

> หมายเหตุ: `data.csv` เป็นข้อมูลตัวอย่างที่สร้างขึ้นเพื่อทดสอบรันโค้ดให้ผ่านทันที ไม่ใช่ชุดข้อมูลข่าวปลอม 1,728 เรื่องจากบทความ

---

## วิธีติดตั้งและรันบนโน้ตบุ๊ก

```bash
git clone https://github.com/TkugG/NOIDEA..git
cd NOIDEA.

# สร้างและเปิดใช้งาน virtual environment (แนะนำ)
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# macOS / Linux:        source .venv/bin/activate

pip install -r requirements.txt
```

### 1. ทดสอบรันกับข้อมูลตัวอย่าง (`data.csv`)

เพราะข้อมูลตัวอย่างมีขนาดเล็ก (30 แถว) จึงลด `--min-df` เป็น `2`:

```bash
python thai_text_clustering.py --input data.csv --column news --k 5 --min-df 2
```

### 2. รันกับไฟล์ CSV ของตัวเอง

ค่าเริ่มต้นในคลาส `ThaiTextClustering` ตั้งไว้ตรงตามบทความ (`max_df=0.25`, `min_df=10`, `ngram_range=(1, 1)`, `sublinear_tf=True`, `random_state=42`):

```bash
python thai_text_clustering.py \
  --input your_file.csv \
  --column text_column \
  --k 5 \
  --min-df 10 \
  --max-df 0.25 \
  --font path/to/ThaiFont.ttf
```

*(ถ้าข้อมูลมีไม่ถึง 100 แถว แนะนำให้ลด `--min-df` ลง เช่น `2` หรือ `3` เพื่อไม่ให้คำถูกกรองออกหมด)*

### ตัวเลือก (Arguments) ที่ใช้ได้

| Argument | ค่าเริ่มต้น | คำอธิบาย |
| :--- | :--- | :--- |
| `--input` | `data.csv` | เส้นทางไฟล์ CSV |
| `--column` | `news` | ชื่อคอลัมน์ที่มีข้อความ |
| `--k` | `5` | จำนวนกลุ่มสำหรับ K-Means |
| `--k-min`, `--k-max` | `2`, `10` | ช่วงค่า `k` สำหรับกราฟ Elbow และ Silhouette |
| `--min-df` | `10` | จำนวนเอกสารขั้นต่ำที่คำต้องปรากฏ |
| `--max-df` | `0.25` | สัดส่วนเอกสารสูงสุดที่คำปรากฏได้ (ตัดคำที่เจอบ่อยเกิน) |
| `--font` | *(ไม่ระบุ)* | เส้นทางไฟล์ฟอนต์ภาษาไทย `.ttf` สำหรับสร้าง Word Cloud |
| `--output-dir` | `outputs` | โฟลเดอร์เก็บไฟล์กราฟและผลลัพธ์ CSV |
| `--no-show` | `False` | บันทึกไฟล์อย่างเดียว ไม่เปิดหน้าต่างกราฟ |

---

## ผลลัพธ์ที่ได้ (ในโฟลเดอร์ `outputs/`)

- `elbow_silhouette.png` — กราฟ Elbow Method และ Silhouette Score
- `clusters_2d.png` — กราฟจัดกลุ่ม 2 มิติด้วย `TruncatedSVD`
- `wordcloud_cluster_<n>.png` — Word Cloud ของแต่ละกลุ่ม (เมื่อมีฟอนต์ภาษาไทย)
- `clustered_results.csv` — ข้อมูลต้นฉบับพร้อมคอลัมน์ `cluster`

---

## แนวทางต่อยอดจากบทความ

- เปลี่ยนตัวแทนข้อความจาก **TF-IDF** เป็น **fastText** หรือ **Contextual Embeddings (เช่น BERT / Sentence Transformers)** เพื่อให้เข้าใจความหมายและบริบทมากขึ้น
- ทดลองเปลี่ยนอัลกอริทึมจัดกลุ่มเป็น **Hierarchical Clustering**, **DBSCAN** หรือ **HDBSCAN** เพื่อเปรียบเทียบผลลัพธ์
- ประยุกต์ใช้กับข้อมูลจริงด้านการศึกษา เช่น คำตอบปลายเปิด ฟีดแบ็กการสอน หรือหัวข้อหลักสูตร
