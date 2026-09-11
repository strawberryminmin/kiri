import os
from dotenv import load_dotenv
load_dotenv(override=True)

from flask import Flask,render_template,request,session,redirect,url_for
from app.components.retriever import create_qa_chain
import threading

app = Flask(__name__)

app.secret_key = os.urandom(24)

from markupsafe import Markup

def nl2br(value):
    return Markup(value.replace("\n","<br>\n"))

app.jinja_env.filters['nl2br'] = nl2br

# Warmup embeddings and vectorstore in background
def warmup():
    try:
        create_qa_chain()
    except Exception:
        pass

threading.Thread(target=warmup, daemon=True).start()

@app.route("/",methods=["GET","POST"])
def index():
    if "messages" not in session:
        session["messages"] =  []

    if request.method == "POST":
        user_input = request.form.get("prompt")

        if user_input:
            messages = session['messages']

            messages.append({"role": "user", "content":user_input})
            session["messages"] = messages

            try:
                qa_chain = create_qa_chain()
                if qa_chain is None:
                    raise Exception("QA chain could not be created. Please ensure GROQ_API_KEY is configured in your .env file and vectorstore is present.")
                
                response = qa_chain.invoke({"query":user_input})

                result = response.get("result","No response")

                messages.append({"role": "assistant", "content":result})
                session["messages"] = messages
            except Exception as e:
                error_msg = f"Error: {str(e)}"

                return render_template(
                    "index.html",
                    messages=session["messages"],
                    error=error_msg
                )
            
        return redirect(url_for("index"))
    return render_template("index.html", messages=session.get("messages", []), error=None)

@app.route("/clear")
def clear():
    session.pop("messages",None)
    return redirect(url_for("index"))

if __name__ =="__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        use_reloader =False
    )