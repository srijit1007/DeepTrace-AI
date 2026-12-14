# DeepTrace Gemini upgrade
Back up backend/main.py and frontend/src/main.tsx. Copy the two folders into the existing project root. Keep face_detection.py (including your NumPy fix), model weights and .env unchanged.
In the activated backend environment: python -m pip install google-genai
Create or edit backend/.env, retaining other settings:
GEMINI_API_KEY=your_actual_key
GEMINI_MODEL=gemini-2.5-flash-lite
Use a model available to your API key. Never commit .env.
Restart backend on port 8000 and refresh the frontend on 5175. Check /api/health for geminiConfigured:true. Tick the optional Gemini review checkbox and run an image you consent to send to Google. Two calls are made per review; quota and charges may apply. If either fails, local results remain available. The JSON export includes Gemini results. The first call receives only the image; the second receives image, scores and forensic maps. No camera metadata or filename is explicitly sent. Live API testing requires your key.
