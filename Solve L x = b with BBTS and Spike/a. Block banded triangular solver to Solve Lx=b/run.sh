
export  OMP_NUM_THREADS=$16
# source ../../mc.defs
echo "Current running core number is: " $OMP_NUM_THREADS


# path="/homes/deng106/hw/hw2a/"
g++ -fopenmp -g block_banded_triangular_v4.c mmio.c matcomput.c -o ./BBTS
./BBTS matrix.mtx vector.mtx x.mtx

