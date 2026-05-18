#include <iostream>
#include <vector>
#include <thread> // Equivalente moderno a <pthread.h>
#include <chrono> // Para medir tiempo

// Configuración
//(256, 512, 1024, 2048, 4096, 8192)
const int N = 256;
const int NUM_HILOS = 8; // Puedes cambiar esto
const int TILE_SIZE = 32;

// Datos globales (Memoria Compartida)
// Al igual que en OpenMP, los hilos comparten estas variables.
std::vector<float> A(N * N);
std::vector<float> B(N * N);
std::vector<float> C(N * N);

// Función del trabajador (lo que haría void* runner en Pthreads)
void worker_function(int thread_id) {
    // 1. Calcular qué parte de la matriz le toca a este hilo
    int rows_per_thread = N / NUM_HILOS;
    int start_row = thread_id * rows_per_thread;
    int end_row = (thread_id == NUM_HILOS - 1) ? N : start_row + rows_per_thread;

    // 2. Algoritmo de Multiplicación (Tiled) aplicado solo a sus filas
    // El bucle 'ii' ahora solo va desde su start_row hasta su end_row
    for (int ii = start_row; ii < end_row; ii += TILE_SIZE) {
        for (int jj = 0; jj < N; jj += TILE_SIZE) {
            for (int kk = 0; kk < N; kk += TILE_SIZE) {
                
                // Mini-multiplicación de bloque
                // Aseguramos no salirnos de los limites (min)
                int i_max = std::min(ii + TILE_SIZE, N);
                int j_max = std::min(jj + TILE_SIZE, N);
                int k_max = std::min(kk + TILE_SIZE, N);

                for (int i = ii; i < i_max; ++i) {
                    for (int j = jj; j < j_max; ++j) {
                        float sum = 0.0f;
                        for (int k = kk; k < k_max; ++k) {
                           // NOTA: Como C es compartido, hay que tener cuidado.
                           // Pero como cada hilo escribe en filas distintas (i), 
                           // no necesitamos candados (mutex). Es "Thread Safe" por diseño.
                           C[i * N + j] += A[i * N + k] * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}

int main() {
    // 1. Inicialización de datos
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            A[i * N + j] = i * 1.0f;
            B[i * N + j] = (i == j) ? 1.0f : 0.0f; // Identidad
            C[i * N + j] = 0.0f;
        }
    }

    std::cout << "Usando Hilos Manuales (C++ Standard) con N=" << N << "\n";
    std::cout << "Hilos lanzados: " << NUM_HILOS << "\n";

    auto start = std::chrono::high_resolution_clock::now();

    // 2. Creación de Hilos (Fork)
    // En Pthreads usaríamos pthread_create. Aquí usamos std::thread.
    std::vector<std::thread> hilos;
    
    for (int i = 0; i < NUM_HILOS; ++i) {
        // Creamos el hilo y le decimos que ejecute 'worker_function' con el argumento 'i'
        hilos.emplace_back(worker_function, i);
    }

    // 3. Esperar a los hilos (Join)
    // En Pthreads usaríamos pthread_join.
    for (auto& t : hilos) {
        t.join(); // El main espera aquí hasta que todos terminen
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> t_msec = end - start;

    std::cout << "-------------------------------------------\n";
    std::cout << "Tiempo de ejecucion: " << t_msec.count() << " ms\n";
    std::cout << "-------------------------------------------\n";

    return 0;
}