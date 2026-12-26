#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <complex>
#include <random>
#include <numbers>
namespace py=pybind11;
using Vec=std::vector<double>;
using C=std::complex<double>;
constexpr double pi=std::numbers::pi;
double N(double x){return std::erfc(-x/std::sqrt(2.))/2;}
double price(double f,double k,double t,double v,double d){
 if(!(f>0&&k>0&&t>=0&&v>=0&&d>0)) throw std::invalid_argument("contract");
 double w=v*std::sqrt(t);
 if(!w)return d*std::max(0.,f-k);
 double a=std::log(f/k)/w+w/2;
 return d*(f*N(a)-k*N(a-w));
}
C cf(C u,double t,const Vec& p){
 auto [v,a,b,x,r]=std::array{p.at(0),p.at(1),p.at(2),p.at(3),p.at(4)};
 C I(0,1),h=a-r*x*I*u,z=u*(u+I),d=sqrt(h*h+x*x*z);
 C m=-x*x*z/(h+d),g=m/(h+d),e=exp(-d*t);
 return exp((a*b*(m*t-2.*log((1.-g*e)/(1.-g)))+v*m*(1.-e)/(1.-g*e))/(x*x));
}
Vec fourier(double f,const Vec& k,double t,const Vec& p,const Vec& u,const Vec& w,int threads){
 if(p.size()!=5||p[3]<=0||w.size()!=u.size()||threads<1||threads>64)throw std::invalid_argument("grid");
 std::vector<C> a,b;
 for(double x:u){a.push_back(cf(C(x,-1),t,p));b.push_back(cf(x,t,p));}
 Vec out(k.size());
 #pragma omp parallel for num_threads(threads)
 for(int i=0;i<(int)k.size();i++){
  double m=std::log(k[i]/f),sum=0;
  for(size_t j=0;j<u.size();j++)
   sum+=w[j]*imag(std::polar(1.,-m*u[j])*(f*a[j]-k[i]*b[j]))/u[j];
  out[i]=(f-k[i])/2+sum/pi;
 }
 return out;
}
PYBIND11_MODULE(qv_native,m){
 m.def("black",&price);
 m.def("fourier",&fourier);
 m.def("greeks",[](double s,double k,double t,double v,double r){
  double d=exp(-r*t),u=sqrt(t),a=log(s/(k*d))/(v*u)+v*u/2,b=a-v*u,pdf=exp(-a*a/2)/sqrt(2*pi);
  return Vec{N(a),pdf/(s*v*u),s*pdf*u,-s*pdf*v/(2*u)-r*k*d*N(b),k*t*d*N(b)};
 });
 m.def("iv",[](double y,double f,double k,double t,double d){
  double l=0,h=12;
  if(t<=0||y<price(f,k,t,0,d)||y>price(f,k,t,h,d))throw std::invalid_argument("bounds");
  for(int i=0;i<55;i++){double x=(l+h)/2;if(price(f,k,t,x,d)<y)l=x;else h=x;}
  return (l+h)/2;
 });
 m.def("mc",[](double f,double k,double t,double v,int n,int seed){
  if(n<=0)throw std::invalid_argument("paths");
  std::mt19937_64 rng(seed);std::normal_distribution<double> z;
  double sum=0;
  for(int i=0;i<n;i++)sum+=std::max(0.,f*exp(-v*v*t/2+v*sqrt(t)*z(rng))-k);
  return sum/n;
 });
}
