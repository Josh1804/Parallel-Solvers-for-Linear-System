# path="/homes/deng106/hw/hw2a/"
g++ -fopenmp -g -w OMP_BBTS.c mmio.c OMPmatcomput.c -o ./OMP_BBTS
./OMP_BBTS matrix.mtx vector.mtx x.mtx

