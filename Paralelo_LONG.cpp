#include <iostream>
#include <vector>
#include <chrono>
#include <omp.h> 
const int N = 2048;
const int NUM_HILOS = 2; 
const int TILE_SIZE = 32;
std::vector<long> A(N * N);
std::vector<long> B(N * N);
std::vector<long> C(N * N);
int main() {
    std::cout << "Usando OpenMP (Tiled) con N = " << N << " [Tipo de dato: LONG]\n";
    std::cout << "Configurando para " << NUM_HILOS << " hilos y TILE_SIZE = " << TILE_SIZE << "\n";
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            A[i * N + j] = (long)i; 
            B[i * N + j] = (i == j) ? 1 : 0; 
            C[i * N + j] = 0;                
        }
    }
    auto start = std::chrono::high_resolution_clock::now();
    omp_set_num_threads(NUM_HILOS);
    int total_procs = omp_get_num_procs();
    int hilos_usados = omp_get_max_threads();
    std::cout << "Procesadores (logicos) disponibles: " << total_procs << "\n";
    std::cout << "Hilos de OpenMP en uso: " << hilos_usados << "\n";
   #pragma omp parallel for
    for (int ii = 0; ii < N; ii += TILE_SIZE) {
        for (int jj = 0; jj < N; jj += TILE_SIZE) {
            for (int kk = 0; kk < N; kk += TILE_SIZE) {
                for (int i = ii; i < ii + TILE_SIZE; ++i) {
                    for (int j = jj; j < jj + TILE_SIZE; ++j) {
                        long sum = 0; 
                        for (int k = kk; k < kk + TILE_SIZE; ++k) {
                            C[i * N + j] += A[i * N + k] * B[k * N + j];
                        }
                    }
                }
            }
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> t_msec = end - start;
    
    std::cout << "-------------------------------------------\n";
    std::cout << "Tiempo de ejecución (OpenMP - Tiled - LONG): " << t_msec.count() << " ms\n";
    std::cout << "-------------------------------------------\n";
  
    return 0;
}