import re
import numpy as np
import random

from gensim.models import Word2Vec
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder

saludo_patterns = [
    "hola",
    "hola chatbot",
    "hola que tal",
    "buenas",
    "buenos dias",
    "buenas tardes",
    "buenas noches",
    "hey",
    "que tal",
    "como estas",
    "hola como estas",
    "saludos",
    "que onda",
    "holaaa"
]

horarios_patterns = [
    "cual es el horario",
    "que horario tienen",
    "a que hora abren",
    "a que hora cierran",
    "horario de atencion",
    "cuando estan abiertos",
    "que dias trabajan",
    "trabajan los fines de semana",
    "horas de servicio",
    "horas disponibles",
    "en que horario atienden",
    "cuando puedo ir",
    "cuales son sus horarios",
    "que dias abren"
]

costos_patterns = [
    "cuanto cuesta",
    "cual es el precio",
    "precio del curso",
    "que costo tiene",
    "cuanto vale",
    "costo de inscripcion",
    "cuanto cobran",
    "cuanto hay que pagar",
    "valor del curso",
    "cuanto cuesta estudiar",
    "precio total",
    "hay algun descuento",
    "formas de pago",
    "cuanto es la colegiatura"
]

ubicacion_patterns = [
    "donde estan ubicados",
    "cual es la direccion",
    "en donde se encuentran",
    "como llego",
    "donde estan",
    "ubicacion",
    "direccion exacta",
    "en que parte de la ciudad",
    "como puedo llegar",
    "donde se ubican",
    "cual es su ubicacion",
    "estan en el centro",
    "como llegar a sus oficinas"
]

contacto_patterns = [
    "numero de telefono",
    "telefono",
    "correo electronico",
    "email",
    "como los contacto",
    "informacion de contacto",
    "como puedo comunicarme",
    "tienen whatsapp",
    "cual es su correo",
    "me puedes dar el telefono",
    "datos de contacto",
    "como los llamo",
    "numero para informes"
]

despedida_patterns = [
    "adios",
    "bye",
    "hasta luego",
    "nos vemos",
    "gracias",
    "muchas gracias",
    "eso es todo",
    "perfecto gracias",
    "ok gracias",
    "vale adios",
    "me despido",
    "hasta pronto",
    "gracias por la informacion"
]

intents = {
    "saludo": {
        "patterns": saludo_patterns,
        "responses": ["Hola 👋 ¿En qué puedo ayudarte?"]
    },
    "horarios": {
        "patterns": horarios_patterns,
        "responses": ["Nuestro horario es de lunes a viernes de 9:00 a 17:00."]
    },
    "costos": {
        "patterns": costos_patterns,
        "responses": ["El costo del curso es de $5,000 MXN por semestre."]
    },
    "ubicacion": {
        "patterns": ubicacion_patterns,
        "responses": ["Estamos ubicados en Carr. Uruapan-Carapan No. 5555 Col La Basilia C.P. 60015"]
    },
    "contacto": {
        "patterns": contacto_patterns,
        "responses": ["Puedes escribirnos a contacto@uruapan.tecnm.mx o llamar al 452 527 5050"]
    },
    "despedida": {
        "patterns": despedida_patterns,
        "responses": ["¡Hasta luego! 😊"]
    }
}


def limpiar_texto(texto):
    texto = texto.lower()
    texto = re.sub(r'[^\w\s]', '', texto)
    return texto.split()


sentences = []
labels = []

for intent, data in intents.items():
    for pattern in data["patterns"]:
        tokens = limpiar_texto(pattern)
        sentences.append(tokens)
        labels.append(intent)

# Word2Vec
w2v_model = Word2Vec(
    sentences,
    vector_size=100,
    window=5,
    min_count=1,
    workers=4
)

def sentence_vector(tokens):
    vectors = []

    for word in tokens:
        if word in w2v_model.wv:
            vectors.append(w2v_model.wv[word])

    if len(vectors) == 0:
        return np.zeros(100)

    return np.mean(vectors, axis=0)

# Crear matriz de características
X = np.array([sentence_vector(s) for s in sentences])

encoder = LabelEncoder()
y = encoder.fit_transform(labels)

# SVM
svm_model = SVC(kernel="rbf", probability=True)
svm_model.fit(X, y)

contexto = {"ultima_intencion": None}

def responder(mensaje):
    tokens = limpiar_texto(mensaje)
    vector = sentence_vector(tokens).reshape(1, -1)
    pred = svm_model.predict(vector)
    prob = svm_model.predict_proba(vector).max()

    if prob < 0.15:
        return "No entendí tu pregunta 🤔 ¿Puedes reformularla?"

    intent = encoder.inverse_transform(pred)[0]
    contexto["ultima_intencion"] = intent

    return random.choice(intents[intent]["responses"])
