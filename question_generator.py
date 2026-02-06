import nltk
from transformers import T5ForConditionalGeneration, T5Tokenizer

# Load Tokenizer & Model
model_name = "valhalla/t5-base-qg-hl"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

# Download NLTK tokenizer
nltk.download('punkt')

def generate_questions(paragraph, num_questions=3, question_type="Remembering"):
    sentences = nltk.sent_tokenize(paragraph)  # Split paragraph into sentences
    questions = []
    
    # Define prompts for different question types
    prompts = {
        "Remembering": "generate question: {} </s>",
        "Understanding": "generate an understanding question: {} </s>",
        "Analysis": "generate an analysis question: {} </s>"
    }

    for sentence in sentences:
        input_text = prompts[question_type].format(sentence)  # Apply selected question type prompt
        inputs = tokenizer(input_text, return_tensors="pt", padding=True)
        output = model.generate(**inputs, max_length=50, num_return_sequences=1)
        
        question = tokenizer.decode(output[0], skip_special_tokens=True)
        questions.append(question)
        
        if len(questions) >= num_questions:
            break

    return questions

# Example Paragraph (Test the function)
if __name__ == "__main__":
    paragraph = "The Taj Mahal is an ivory-white marble mausoleum on the right bank of the river Yamuna in Agra, India."
    questions = generate_questions(paragraph, num_questions=3)

    # Print Questions
    for i, q in enumerate(questions, 1):
        print(f"Question {i}: {q}")