import openai
import json
import random

openai.api_key = "AIzaSyBXQ0Tr7aCWEZ0nuDrE7vhIhpSUDbHWJRY"

def gerar_dados(dominio="Engenharia de Dados"):
    dataset = []
    prompt_sistema = f"Você é um especialista em {dominio}. Gere pares de instrução e resposta técnica."
    
    for i in range(50):
        response = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": prompt_sistema},
                {"role": "user", "content": "Gere uma pergunta técnica e uma resposta detalhada."}
            ]
        )
        # Exemplo simplificado de extração
        texto = response.choices[0].message.content
        dataset.append({"instruction": f"Questão {i}", "output": texto})
    
    # Divisão 90/10 [cite: 10]
    random.shuffle(dataset)
    split = int(len(dataset) * 0.9)
    train_data = dataset[:split]
    test_data = dataset[split:]

    with open("dataset_sintetico.jsonl", "w") as f:
        for entry in dataset:
            json.dump(entry, f)
            f.write("\n")

if __name__ == "__main__":
    gerar_dados()
