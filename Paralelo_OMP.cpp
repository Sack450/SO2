#include <iostream>
#include <vector>
#include <chrono>
#include <omp.h> // Cabecera de OpenMP

//(256, 512, 1024, 2048, 4096, 8192)
const int N = 512;

// variar el número de hilos.
const int NUM_HILOS = 2; 

//tamaño de la submatriz 
const int TILE_SIZE = 32;

std::vector<float> A(N * N);
std::vector<float> B(N * N);
std::vector<float> C(N * N);

int main() {
    std::cout << "Usando OpenMP (Tiled) con N = " << N << "\n";
    std::cout << "Configurando para " << NUM_HILOS << " hilos y TILE_SIZE = " << TILE_SIZE << "\n";

 
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            A[i * N + j] = i * 1.0f; 
            B[i * N + j] = (i == j) ? 1.0f : 0.0f;
            C[i * N + j] = 0.0f; //  Inicializamos C a 0
        }
    }

 
    auto start = std::chrono::high_resolution_clock::now();

    omp_set_num_threads(NUM_HILOS);

    // Obtenemos los procesadores totales y los hilos que se usarán
    int total_procs = omp_get_num_procs();
    int hilos_usados = omp_get_max_threads();
    
    std::cout << "Procesadores (logicos) disponibles: " << total_procs << "\n";
    std::cout << "Hilos de OpenMP en uso: " << hilos_usados << "\n";


   #pragma omp parallel for
    for (int ii = 0; ii < N; ii += TILE_SIZE) {
        for (int jj = 0; jj < N; jj += TILE_SIZE) {
            for (int kk = 0; kk < N; kk += TILE_SIZE) {
                
                // Mini-multiplicación de C[ii,jj] += A[ii,kk] * B[kk,jj]
                for (int i = ii; i < ii + TILE_SIZE; ++i) {
                    for (int j = jj; j < jj + TILE_SIZE; ++j) {
                        // El orden k,j o j,k aquí adentro es importante
                        // Este bucle 'k' calcula la suma de productos
                        for (int k = kk; k < kk + TILE_SIZE; ++k) {
                            C[i * N + j] += A[i * N + k] * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
    // --- Fin de la lógica de bloques ---
 

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> t_msec = end - start;
    
    std::cout << "-------------------------------------------\n";
    std::cout << "Tiempo de ejecución (OpenMP - Tiled): " << t_msec.count() << " ms\n";
    std::cout << "-------------------------------------------\n";

  
    return 0;
}