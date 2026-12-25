[← กลับหน้าแรก](../README.md)

# เก็บ corpus อัตโนมัติและตรวจ license

นอกจากเก็บ transcript ของ agent บนเครื่องแล้ว `noseknows` ยังมี **Corpus Factory** (`corpus_factory.py`) ที่ไม่ต้องลงอะไรเพิ่ม ใช้ดึงข้อมูล ตัดตัวซ้ำ ตรวจ license และจัดระเบียบ dataset, งานวิจัยล่าสุด และ repo โอเพนซอร์ส สำหรับ **RAG** และ **Fine-tuning** แยกตามหมวด:

- **หมวด**: `rag_frontier`, `cyber_blue`, `cyber_red`, `cyber_purple`, `cyber_yellow`, `devsecops_coding`, `thai_ocr`, `thai_speech`, `thai_nlp_code`
- **ด่านตรวจ license แบบเข้มงวด**:
  - **ฟรี / ใช้เชิงพาณิชย์ได้แบบ permissive** (`MIT`, `Apache-2.0`, `CC0`, `CC-BY`, `BSD`, `NVIDIA Open Model License`) -> ส่งออกไปทั้ง `rag/<category>/chunks.jsonl` และ `finetune/<category>/sft.jsonl`
  - **ShareAlike / Copyleft** (`CC-BY-SA`, `GPL`) -> เก็บใน `rag/` (ติดธงไว้) และไม่ใส่ใน `finetune/` โดยค่าเริ่มต้น
  - **เสียเงิน / ห้ามใช้เชิงพาณิชย์ / RAIL-M / ต้องขอสิทธิ์ / ไม่ทราบ license** -> ไม่ใส่ใน pool ฟรี และบันทึกลง `to_buy/to_buy_list.jsonl` และ `to_buy/TO_BUY_LIST.md`
  - **license รายแถว**: แถวที่บอก license ของตัวเองต้องเป็นแบบฟรีด้วย จะเขียนเป็นรหัส ชื่อเต็ม หรือรายการก็ได้ ชื่อที่ไม่รู้จักถือว่าใช้ไม่ได้ และถ้าอ่านการ์ดของ dataset ไม่สำเร็จ (นอกจากไม่มีการ์ดจริง ๆ) จะข้ามไปก่อนแล้วลองใหม่รอบหน้า
- **ตัดตัวซ้ำทั้งระบบ**: canonical ID ใน SQLite, hash SHA-256 ของเนื้อหาและชื่อเรื่อง และตัวกรองข้อมูลที่ใกล้เคียงกันด้วย 3-gram Jaccard กันไม่ให้ซ้ำข้ามรอบที่ตั้งเวลาไว้ทุก 5 ชั่วโมง
- **ตรวจสิทธิ์ distillation ของ open-weight model**: ส่งออกสิทธิ์ distillation และสิทธิ์ข้อมูลสังเคราะห์เชิงพาณิชย์ที่ตรวจแล้ว (`distillation/DISTILLATION_AUDIT.md`)
- **เก็บไว้ในเครื่อง**: เลือกโฟลเดอร์ได้ด้วย `--staging-dir` หรือตัวแปร `NOSEKNOWS_STAGING`

```bash
# รันการดึงข้อมูลหนึ่งรอบ: ตัดตัวซ้ำ ผ่านด่าน license และให้สภา 10 บอตตรวจ
python3 noseknows/factory.py scrape --staging-dir ~/noseknows-corpus

# ส่งออกรายงานสิทธิ์ distillation และข้อมูลสังเคราะห์ของ open-weight model
python3 noseknows/factory.py distillation
```
