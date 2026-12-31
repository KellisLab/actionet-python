// Prototype of the P9 transfer (../P9_backed_subset_read_persist.md, P9.8 and P9.11). Not part of any build; delete it when slice B lands.
// CSR with float64 data and int32 indices, unfiltered chunks. Any order of rows, duplicates included; columns in ascending order, without duplicates.
// compare.py builds the reference with the installed actionet and runs this program.
//
// macOS: clang++ -O3 -std=c++17 -Xpreprocessor -fopenmp -I/opt/homebrew/opt/{libomp,hdf5}/include -L/opt/homebrew/opt/{libomp,hdf5}/lib \
//            -lomp -lhdf5 transfer_prototype.cpp -o transfer_prototype
// Linux: g++ -O3 -std=c++17 -fopenmp transfer_prototype.cpp -lhdf5 -o transfer_prototype
#include <hdf5.h>
#include <omp.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
using C = std::chrono::steady_clock; static double el(C::time_point a){ return std::chrono::duration<double>(C::now()-a).count(); }
#define CK(x) do{ if((x)<0){ fprintf(stderr,"HDF5 failure line %d\n",__LINE__); exit(1);} }while(0)
static void io(bool wr,hid_t ds,hid_t t,hsize_t o,hsize_t n,void*b){ if(!n) return; hid_t fs=H5Dget_space(ds); CK(H5Sselect_hyperslab(fs,H5S_SELECT_SET,&o,nullptr,&n,nullptr)); hid_t ms=H5Screate_simple(1,&n,nullptr); CK(wr?H5Dwrite(ds,t,ms,fs,H5P_DEFAULT,b):H5Dread(ds,t,ms,fs,H5P_DEFAULT,b)); H5Sclose(ms); H5Sclose(fs); }
static std::vector<int64_t> load(const char*p){ FILE*f=fopen(p,"rb"); fseek(f,0,SEEK_END); size_t n=ftell(f)/8; rewind(f); std::vector<int64_t> v(n); if(fread(v.data(),8,n,f)!=n) exit(1); fclose(f); return v; }
int main(int argc,char**argv){ // src dst rows.bin cols.bin|- batchMB fsyncMB(0=end only) cache(0/1)
  auto t0=C::now(); auto rows=load(argv[3]); bool colsub=strcmp(argv[4],"-"); std::vector<int64_t> cols; if(colsub) cols=load(argv[4]);
  size_t B=(size_t)atoi(argv[5])<<20, FS=(size_t)atoi(argv[6])<<20; bool cache=atoi(argv[7]);
  hid_t f=H5Fopen(argv[1],H5F_ACC_RDONLY,H5P_DEFAULT); CK(f); hid_t dapl=H5Pcreate(H5P_DATASET_ACCESS); if(!cache) CK(H5Pset_chunk_cache(dapl,1,0,1.0));
  hid_t sd=H5Dopen2(f,"X/data",dapl), si=H5Dopen2(f,"X/indices",dapl), sp=H5Dopen2(f,"X/indptr",H5P_DEFAULT); CK(sd);CK(si);CK(sp);
  hsize_t np; hid_t s=H5Dget_space(sp); H5Sget_simple_extent_dims(s,&np,nullptr); H5Sclose(s); std::vector<int64_t> ip(np); CK(H5Dread(sp,H5T_NATIVE_INT64,H5S_ALL,H5S_ALL,H5P_DEFAULT,ip.data()));
  hsize_t chunk; hid_t pl=H5Dget_create_plist(sd); H5Pget_chunk(pl,1,&chunk); H5Pclose(pl);
  std::vector<int32_t> map; if(colsub){ hsize_t sh[2]; hid_t xg=H5Gopen2(f,"X",H5P_DEFAULT); hid_t at2=H5Aopen(xg,"shape",H5P_DEFAULT); CK(H5Aread(at2,H5T_NATIVE_HSIZE,sh)); H5Aclose(at2); H5Gclose(xg); map.assign(std::max(sh[0],sh[1]),-1); for(size_t k=0;k<cols.size();++k) map[cols[k]]=(int32_t)k; }
  size_t R=rows.size(); std::vector<int64_t> op(R+1,0); hsize_t fixed=0; for(auto r:rows) fixed+=ip[r+1]-ip[r];
  hid_t g=H5Fcreate(argv[2],H5F_ACC_TRUNC,H5P_DEFAULT,H5P_DEFAULT); CK(g); hid_t gx=H5Gcreate2(g,"X",H5P_DEFAULT,H5P_DEFAULT,H5P_DEFAULT); hid_t dc=H5Pcreate(H5P_DATASET_CREATE); CK(H5Pset_chunk(dc,1,&chunk)); CK(H5Pset_fill_time(dc,H5D_FILL_TIME_NEVER));
  hsize_t sz=colsub?0:fixed, mx=H5S_UNLIMITED; hid_t sps=H5Screate_simple(1,&sz,colsub?&mx:nullptr);
  hid_t dd=H5Dcreate2(gx,"data",H5T_IEEE_F64LE,sps,H5P_DEFAULT,dc,dapl), di=H5Dcreate2(gx,"indices",H5T_STD_I32LE,sps,H5P_DEFAULT,dc,dapl); CK(dd);CK(di);
  size_t cap=B/24+200000; std::unique_ptr<double[]> bd(new double[cap*2]), od(new double[cap+chunk]); std::unique_ptr<int32_t[]> bi(new int32_t[cap*2]), oi(new int32_t[cap+chunk]);
  double tr=0,tp=0,tw=0,tf=0; hsize_t written=0; size_t tail=0,since=0,nsp=0; std::vector<int64_t> uq,at,where; std::vector<std::pair<int64_t,int64_t>> ord;
  auto put=[&](size_t n){ auto t=C::now(); hsize_t end=written+n; if(colsub){ CK(H5Dset_extent(dd,&end)); CK(H5Dset_extent(di,&end)); } io(true,dd,H5T_NATIVE_DOUBLE,written,n,od.get()); io(true,di,H5T_NATIVE_INT32,written,n,oi.get()); written=end; tw+=el(t); since+=n*12;
    if(FS&&since>=FS){ t=C::now(); CK(H5Fflush(g,H5F_SCOPE_LOCAL)); void*h; CK(H5Fget_vfd_handle(g,H5P_DEFAULT,&h)); fsync(*(int*)h); tf+=el(t); since=0; } };
  for(size_t b=0;b<R;){ size_t e=b,n=0; while(e<R){ size_t c=ip[rows[e]+1]-ip[rows[e]]; if(e>b&&n+c>cap) break; n+=c; ++e; }
    ord.clear(); for(size_t k=b;k<e;++k) ord.push_back({rows[k],(int64_t)k}); std::sort(ord.begin(),ord.end()); where.assign(e-b,0);
    auto t=C::now(); size_t fill=0;
    for(size_t k=0;k<ord.size();){ size_t q=k+1; int64_t a=ip[ord[k].first], z=ip[ord[k].first+1]; while(q<ord.size()){ int64_t na=ip[ord[q].first], nz=ip[ord[q].first+1]; if((na-z)*12>65536 || fill+(nz-a)>cap*2) break; z=std::max(z,nz); ++q; }
      io(false,sd,H5T_NATIVE_DOUBLE,a,z-a,bd.get()+fill); io(false,si,H5T_NATIVE_INT32,a,z-a,bi.get()+fill); ++nsp; for(;k<q;++k) where[ord[k].second-b]=fill+(ip[ord[k].first]-a); fill+=z-a; }
    tr+=el(t); t=C::now(); at.assign(e-b+1,0);
    #pragma omp parallel for schedule(static)
    for(size_t k=b;k<e;++k){ size_t c=ip[rows[k]+1]-ip[rows[k]]; if(colsub){ const int32_t*x=bi.get()+where[k-b]; size_t m=0; for(size_t p=0;p<c;++p) m+=map[x[p]]>=0; c=m; } at[k-b+1]=c; }
    for(size_t k=0;k<e-b;++k){ at[k+1]+=at[k]; op[b+k+1]=op[b]+at[k+1]; }
    #pragma omp parallel for schedule(static)
    for(size_t k=b;k<e;++k){ const int32_t*x=bi.get()+where[k-b]; const double*v=bd.get()+where[k-b]; size_t q=tail+at[k-b], c=ip[rows[k]+1]-ip[rows[k]]; if(!colsub){ memcpy(od.get()+q,v,c*8); memcpy(oi.get()+q,x,c*4); } else for(size_t p=0;p<c;++p){ int32_t o=map[x[p]]; if(o>=0){ od[q]=v[p]; oi[q]=o; ++q; } } }
    tp+=el(t); size_t have=tail+at[e-b]; size_t whole=have-have%chunk; if(whole){ put(whole); memmove(od.get(),od.get()+whole,(have-whole)*8); memmove(oi.get(),oi.get()+whole,(have-whole)*4); } tail=have-whole; b=e; }
  if(tail) put(tail);
  hsize_t n1=R+1; hid_t s1=H5Screate_simple(1,&n1,nullptr); hid_t dp=H5Dcreate2(gx,"indptr",H5T_STD_I32LE,s1,H5P_DEFAULT,H5P_DEFAULT,H5P_DEFAULT); CK(H5Dwrite(dp,H5T_NATIVE_INT64,H5S_ALL,H5S_ALL,H5P_DEFAULT,op.data())); H5Dclose(dp); H5Dclose(dd); H5Dclose(di);
  auto t=C::now(); CK(H5Fflush(g,H5F_SCOPE_LOCAL)); void*h; CK(H5Fget_vfd_handle(g,H5P_DEFAULT,&h)); fsync(*(int*)h); tf+=el(t); H5Gclose(gx); H5Fclose(g);
  printf("%5.2f s | read %.2f pack %.2f write %.2f sync %.2f  spans %zu\n",el(t0),tr,tp,tw,tf,nsp); }
