import streamlit as st
from transformers import T5Tokenizer, T5ForConditionalGeneration
import nltk

# Ensure required NLTK data is available
nltk.download("punkt")

# Load Model
model_name = "google/flan-t5-small"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

# Function to generate questions
def generate_questions(paragraph, num_questions=3, question_type="Remembering"):
    sentences = nltk.sent_tokenize(paragraph)  # Split paragraph into sentences
    questions = []
    
    # Define prompts for different question types
    prompts = {
    "Remembering": "Generate a factual recall question from this sentence: '{}'. Keep it simple and direct.",
    "Understanding": "Generate a conceptual question that tests comprehension of this sentence: '{}'. Explain 'how' or 'why'.",
    "Analysis": "Generate a deep analytical question that requires reasoning from this sentence: '{}'. Compare, contrast, or predict.",
    "Applying": "Generate an application-based question from this sentence: '{}'. Ask how it can be used in real life.",
    "Evaluating": "Generate a critical evaluation question based on this sentence: '{}'. Assess validity, relevance, or effectiveness.",
    "Creating": "Generate a question that encourages creative thinking from this sentence: '{}'. Suggest new ideas or improvements."
    }

    for sentence in sentences:
        input_text = prompts[question_type].format(sentence)  # Apply selected question type prompt
        print(f"Prompt: {input_text}")  # Debugging - Check input prompt

        inputs = tokenizer(input_text, return_tensors="pt", padding=True)
        output = model.generate(**inputs, max_length=50, num_return_sequences=1)

        question = tokenizer.decode(output[0], skip_special_tokens=True)
        print(f"Generated Question: {question}")  # Debugging - Check generated output

        questions.append(question)

        if len(questions) >= num_questions:
            break  # Stop when required number of questions are generated

    return questions  # Ensure return is outside the loop

# Streamlit UI
st.title("Question Generator")
st.write("Enter a paragraph and generate questions.")

paragraph = st.text_area("Enter your paragraph here:")

# Unique slider key
num_questions = st.slider("Select number of questions:", min_value=1, max_value=10, value=3, key="num_questions_slider")

# Unique radio button key
question_type = st.sidebar.radio(
    "Select Question Type",
    ["Remembering", "Understanding", "Analysis", "Applying", "Evaluating", "Creating"],
    key="question_type_radio"
)

if st.button("Generate Questions"):
    if paragraph.strip():
        questions = generate_questions(paragraph, num_questions, question_type)
        for i, q in enumerate(questions, 1):
            st.write(f"Question {i}: {q}")
    else:
        st.warning("Please enter a paragraph!")