from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import ollama  # Make sure to install: pip install ollama
from video_generator import generate_video  
from fastapi import HTTPException
import requests
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import json
import datetime

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Firebase Config
with open("config.json", "r") as f:
    config = json.load(f)

DB_URL = config["dbUrl"]
NODE = config["node"]

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def save_to_firebase(user_id, user_message, bot_message):
    url = f"{DB_URL}/{NODE}/{user_id}.json"
    chat_data = {
        "user_message": user_message,
        "bot_message": bot_message,
        "timestamp": datetime.datetime.now().isoformat()  # Add timestamp
    }
    response = requests.post(url, json=chat_data)
    return response.json()


def chat_with_llm(word, actual_phonemes_with_scores, user_said_word=None):
    print("🤖 Thinking...")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
    
    # Create a detailed analysis of phoneme scores
    phoneme_analysis = ""
    if actual_phonemes_with_scores:
        phoneme_analysis = "Here's how you pronounced each sound:\n"
        for i, phoneme_data in enumerate(actual_phonemes_with_scores):
            score = phoneme_data.get('accuracy_score', 0)
            phoneme = phoneme_data.get('phoneme', '')
            if score >= 80:
                status = "excellent"
            elif score >= 60:
                status = "good"
            else:
                status = "needs improvement"
            phoneme_analysis += f"- '{phoneme}': {score}/100 ({status})\n"
    
    # Check if user said the target word
    word_correction = ""
    if user_said_word and user_said_word.lower() != word.lower():
        word_correction = f"\nNote: You said '{user_said_word}', but we're practicing the word '{word}'. "
    
    prompt = (
        f"The word to pronounce is: '{word}'{word_correction}\n\n"
        f"{phoneme_analysis}\n"
        f"Give feedback on the pronunciation and suggest improvements. Focus on the phonemes that are not pronounced correctly.\n\n"
        f"If all the phonemes are accurate with accuracy score greater than 75, say 'Great job!' and move on to the next word.\n\n"
        f"IMPORTANT: Your response must be valid SSML for Google Cloud Text-to-Speech.\n"
        f"Start with <speak> and end with </speak>.\n"
        f"Use <prosody> tags for emphasis and <break> for pauses.\n"
        f"Do NOT use <phoneme> tags as they are not supported.\n"
        f"If the user said a different word than the target word, gently correct them and ask them to say the target word.\n"
        f"Always mention the target word clearly in your response.\n"
        f"Example format:\n"
        f"<speak>Great job! <prosody rate='slow'>Let's try saying 'rabbit' again.</prosody> <break time='500ms'/> You're doing wonderful!</speak>"
    )
    print(prompt)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=prompt)
    ]
    response = llm.invoke(messages)
    reply = response.content.strip()
    
    # Ensure the response starts and ends with speak tags
    if not reply.startswith('<speak>'):
        reply = f'<speak>{reply}</speak>'
    if not reply.endswith('</speak>'):
        reply = f'{reply}</speak>'
    
    print(f"🤖 Bot: {reply}")
    return reply

    
@app.post("/receive-data")
async def receive_data(request: Request):
    try:
        data = await request.json()
        user_id = data.get("user_id")  # Pass user ID from frontend
        user_message = data.get("text", "")
        print("Received data:", data)

        # Get Ollama response
        response = ollama.generate(
            model='mistral',
            prompt=data.get('text', '')
        )
        
        ollama_response = response['response']
        print("Ollama response:", ollama_response)

        # Generate video from Ollama response
        video_url = generate_video(ollama_response)  # Use your existing function

        # Save conversation to Firebase
        save_to_firebase(user_id, user_message, ollama_response)
        
        return {
            "status": "success",
            "text_response": ollama_response,
            "video_url": video_url  # Add this to response
        }
    
    
        
    except Exception as e:
        print("Error processing request:", str(e))
        return {"status": "error", "detail": str(e)}
    
# Add this new endpoint to fetch chat history
@app.get("/get-chats/{user_id}")
async def get_chats(user_id: str):
    try:
        url = f"{DB_URL}/{NODE}/{user_id}.json"
        response = requests.get(url)
        data = response.json()
        
        if not data:
            return {"chats": []}
            
        # Extract messages and filter by today
        today = datetime.datetime.now().date()
        chats = []
        for key, value in data.items():
            if 'timestamp' in value:
                msg_date = datetime.datetime.fromisoformat(value['timestamp']).date()
                if msg_date == today:
                    chats.append({
                        'user_message': value.get('user_message', ''),
                        'bot_message': value.get('bot_message', ''),
                        'time': value.get('timestamp', '')
                    })
        return {"chats": chats}
        
    except Exception as e:
        print("Error fetching chats:", str(e))
        return {"chats": []}

    

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

