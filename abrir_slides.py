import http.server
import socketserver
import webbrowser
import threading
import os

PORT = 8000
FILE = "slides_apresentacao.html"
URL = f"http://localhost:{PORT}/{FILE}"

class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        # Silencia logs do servidor
        pass

def start_server():
    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        httpd.serve_forever()

if __name__ == "__main__":
    if not os.path.exists(FILE):
        print(f"Erro: {FILE} não encontrado no diretório atual.")
        exit(1)

    threading.Thread(target=start_server, daemon=True).start()
    print(f"Servidor iniciado em {URL}")
    webbrowser.open(URL)

    print("Pressione Ctrl+C para encerrar.")
    try:
        while True:
            pass
    except KeyboardInterrupt:
        print("\nServidor encerrado.")
