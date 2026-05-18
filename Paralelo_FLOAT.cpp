#include <iostream>
#include <vector>
#include <chrono>
#include <omp.h> // Cabecera de OpenMP

// (256, 512, 1024, 2048, 4096, 8192)
const int N = 4096;

// Variar el número de hilos.
const int NUM_HILOS = 8; 

// Tamaño de la submatriz 
const int TILE_SIZE = 32;

int main() {
    std::cout << "Usando OpenMP (Tiled) con N = " << N << "\n";
    std::cout << "Configurando para " << NUM_HILOS << " hilos y TILE_SIZE = " << TILE_SIZE << "\n";

    // --- CÁLCULO DE USO DE MEMORIA ---
    // Calculamos el tamaño total de los datos
    // Usamos size_t para asegurar que quepa el número si N es muy grande (ej. 8192)
    size_t num_elementos = (size_t)N * N;
    size_t bytes_totales = num_elementos * sizeof(float) * 3; // Multiplicamos por 3 (Matrices A, B y C)
    double megabytes = bytes_totales / (1024.0 * 1024.0);
    // ---------------------------------

    // Asignación de memoria (Aquí es donde se consume la RAM realmente)
    std::vector<float> A(num_elementos);
    std::vector<float> B(num_elementos);
    std::vector<float> C(num_elementos);

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            A[i * N + j] = i * 1.0f; 
            B[i * N + j] = (i == j) ? 1.0f : 0.0f;
            C[i * N + j] = 0.0f; 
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
    std::cout << "Tiempo de ejecución (OpenMP - Tiled): " << t_msec.count() << " ms\n";
    std::cout << "Memoria RAM utilizada (A+B+C): " << megabytes << " MB\n";
    std::cout << "-------------------------------------------\n";

    return 0;
}