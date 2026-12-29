from utils.search import build
from utils import telemetry

@telemetry.measured('index','Векторный индекс и публикация','storage')
def main():
    build()

if __name__=='__main__': main()
