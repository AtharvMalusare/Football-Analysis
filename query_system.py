import chromadb
import ollama
import json
import cv2

client = chromadb.PersistentClient(path="./tactical_db")
collection = client.get_collection(name="soccer_tactics")

user_query = input("\n Tactical Query: ")
results = collection.query(query_texts=[user_query], n_results=1)

metadata = results['metadatas'][0][0]
target_frame = metadata['start_frame']
raw_data = json.loads(metadata['raw_json'])

# Extraction from annotated video (output video)
video_path = 'output_videos/output_video.avi' 
cap = cv2.VideoCapture(video_path)
cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
ret, frame = cap.read()
cv2.imwrite('ai_context.jpg', frame)
cap.release()

# Final Multimodal Analysis
combined_prompt = f"""You are a Master Football Analyst. 
The image shows the field with my Computer Vision tracking overlays.
The following data covers the 5 seconds leading up to this frame:

{results['documents'][0][0]}

USER QUESTION: {user_query}
"""

response = ollama.chat(model='llava', messages=[
    {'role': 'user', 'content': combined_prompt, 'images': ['ai_context.jpg']}
])

print("\n🏆 TACTICAL ANALYSIS:\n" + response['message']['content'])