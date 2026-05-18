#include <iostream>
#include <vector>
#include <mpi.h>
#include <thread> // Para detectar núcleos físicos
#include <iomanip> // Para formato de salida bonito :v
//(256, 512, 1024, 2048, 4096, 8192)
const int N = 256; 

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int world_rank;
    int world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    // Verificación de seguridad
    if (N % world_size != 0) {
        if (world_rank == 0) std::cerr << "Error: N debe ser divisible por el numero de procesos." << std::endl;
        MPI_Finalize();
        return -1;
    }

    int rows_per_process = N / world_size;
    int elements_per_process = rows_per_process * N;

    std::vector<float> A;
    std::vector<float> B(N * N);
    std::vector<float> C;
    std::vector<float> local_A(elements_per_process);
    std::vector<float> local_C(elements_per_process);

    // Variables de tiempo
    double start_time, end_time;

    // --- PREPARACIÓN (Rank 0) ---
    if (world_rank == 0) {
        A.resize(N * N);
        C.resize(N * N);
        
        // Información del sistema
        unsigned int n_threads_cpu = std::thread::hardware_concurrency();

        std::cout << "===========================================\n";
        std::cout << "   MULTIPLICACION DE MATRICES CON MPI      \n";
        std::cout << "===========================================\n";
        std::cout << "Tamaño de Matriz (NxN) : " << N << " x " << N << "\n";
        std::cout << "Nucleos Logicos CPU    : " << n_threads_cpu << "\n";
        std::cout << "Procesos MPI lanzados  : " << world_size << "\n";
        std::cout << "-------------------------------------------\n";

        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                A[i * N + j] = i * 1.0f;
                B[i * N + j] = (i == j) ? 1.0f : 0.0f;
            }
        }
    }

    // Sincronizamos todos los procesos antes de empezar a medir el tiempo
    MPI_Barrier(MPI_COMM_WORLD); 
    start_time = MPI_Wtime(); // <--- INICIO CRONÓMETRO

    // --- COMUNICACIÓN (Scatter/Bcast) ---
    MPI_Scatter(A.data(), elements_per_process, MPI_FLOAT, 
                local_A.data(), elements_per_process, MPI_FLOAT, 
                0, MPI_COMM_WORLD);

    MPI_Bcast(B.data(), N * N, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // --- CÁLCULO ---
    for (int i = 0; i < rows_per_process; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += local_A[i * N + k] * B[k * N + j];
            }
            local_C[i * N + j] = sum;
        }
    }

    // --- RECOLECCIÓN ---
    MPI_Gather(local_C.data(), elements_per_process, MPI_FLOAT,
               C.data(), elements_per_process, MPI_FLOAT,
               0, MPI_COMM_WORLD);

    // Detenemos cronómetro
    end_time = MPI_Wtime(); 

    // --- RESULTADOS (Rank 0) ---
    if (world_rank == 0) {
        double duration = (end_time - start_time) * 1000.0; // Convertir a milisegundos

        std::cout << "-------------------------------------------\n";
        std::cout << std::fixed << std::setprecision(4); // 4 decimales
        std::cout << "Tiempo de Ejecucion    : " << duration << " ms\n";
        std::cout << "===========================================\n";
    }

    MPI_Finalize();
    return 0;
}