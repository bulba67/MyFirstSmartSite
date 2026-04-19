from flask import Flask, render_template, request
from torchgen.packaged.autograd.gen_view_funcs import returns_multi_tensor
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

sentiment_analyzer = pipeline("sentiment-analysis", model = "blanchefort/rubert-base-cased-sentiment")

app = Flask(__name__)
sentiment_analyzer=pipeline(
    task="sentiment-analysis",
    model="blanchefort/rubert-base-cased-sentiment",
)
#genrator=pipeline("text-generation",model="sberbank-ai/rugpt3medium_based_on_gpt2")
tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")

def generate_recommendation(mood):
    prompt = (f"посоветуй один популярный фильм для человека у которого {mood} настроение.")
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_length=70,
        do_sample=True,
        top_p=0.9,
        temperature=0.9
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text[len(prompt):].strip()

@app.route('/', methods=['GET', 'POST'])
def index():
    recommendation =""
    user_text = ""
    if request.method == 'POST':
        user_text = request.form['message']
        result = sentiment_analyzer(user_text)[0]
        label = result["label"]
        if label == "POSITIVE":
            mood = "У ТЕБЯ ОТЛИЧНОЕ НАСТРОЕНИЕ"
        elif label == "NEGATIVE":
            mood = "тебе грустно"
        else:
            mood = "нейтральное настоение"

        ai_text = generate_recommendation(mood)
        recommendation =f"Настроение:{mood}.<br>Рекомендация: {ai_text}"
    return render_template("index.html", user_text=user_text,recommendation=recommendation)

if __name__ == '__main__':
    app.run(debug=True)