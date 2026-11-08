# export API_BASE_URL="http://localhost:8000/v1"
export API_BASE_URL="https://openrouter.ai/api/v1"
export MODEL_NAME="deepseek/deepseek-v3.1-base"
: "${HYPERBOLIC_API_KEY:?Set HYPERBOLIC_API_KEY to your OpenRouter API key before running this script}"
export HYPERBOLIC_API_KEY
python analyse/reg-share.py