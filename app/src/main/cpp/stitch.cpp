#include <jni.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#if __has_include(<opencv2/features.hpp>)
#include <opencv2/features.hpp>
#else
#include <opencv2/features2d.hpp>
#endif
#include <opencv2/stitching/warpers.hpp>
#include <opencv2/stitching/detail/matchers.hpp>
#include <opencv2/stitching/detail/motion_estimators.hpp>
#include <opencv2/stitching/detail/seam_finders.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
using namespace cv;
using std::string; using std::vector;
typedef vector<uchar> Bytes;

static float toLin(float v){return v<=0.04045f?v/12.92f:std::pow((v+0.055f)/1.055f,2.4f);}
static float toEnc(float v){return v<=0.0031308f?v*12.92f:1.055f*std::pow(v,1/2.4f)-0.055f;}
static uint32_t be32(const uchar*p){return (uint32_t)p[0]<<24|(uint32_t)p[1]<<16|(uint32_t)p[2]<<8|(uint32_t)p[3];}
static void put32(Bytes&b,uint32_t v){for(int s=24;s>=0;s-=8)b.push_back(v>>s);}
static Bytes chunk(const char*type,const Bytes&data){
  Bytes c; put32(c,data.size()); c.insert(c.end(),type,type+4); c.insert(c.end(),data.begin(),data.end());
  uint32_t crc=~0u;
  for(size_t i=4;i<c.size();i++){crc^=c[i];for(int k=0;k<8;k++)crc=crc>>1^(0xEDB88320u&(0u-(crc&1)));}
  put32(c,~crc); return c;
}
// Returns the source ICC chunk (may be empty). Rejects untagged or non-P3 cICP files.
static Bytes profileOf(const string&path){
  std::ifstream f(path,std::ios::binary); uchar h[8]; f.read((char*)h,8);
  Bytes icc; bool tagged=false;
  while(f.read((char*)h,8)){
    uint32_t n=be32(h); string t((char*)h+4,4);
    if(t=="IDAT"||n>(1u<<24))break;
    Bytes d(n); f.read((char*)d.data(),n); f.ignore(4);
    if(t=="iCCP"){icc=chunk("iCCP",d);tagged=true;}
    if(t=="cICP"&&n==4){if(d[0]!=12||d[1]!=13)throw std::runtime_error("INPUT IS NOT DISPLAY P3");tagged=true;}
  }
  if(!tagged)throw std::runtime_error("INPUT HAS NO COLOUR PROFILE");
  return icc;
}
static Mat load(const string&p){
  Mat m=imread(p,IMREAD_COLOR|IMREAD_ANYDEPTH);
  if(m.empty())throw std::runtime_error("CANNOT READ INPUT");
  if(m.depth()==CV_8U)m.convertTo(m,CV_16U,257);
  return m;
}
static Rect largestRect(const Mat&mask){
  vector<int> h(mask.cols+1,0); Rect best; long long area=0;
  for(int y=0;y<mask.rows;y++){
    const uchar*r=mask.ptr(y); vector<int> st;
    for(int x=0;x<=mask.cols;x++){
      if(x<mask.cols)h[x]=r[x]?h[x]+1:0;
      while(!st.empty()&&h[st.back()]>=h[x]){
        int H=h[st.back()];st.pop_back();int l=st.empty()?0:st.back()+1;
        if((long long)H*(x-l)>area){area=(long long)H*(x-l);best=Rect(l,y-H+1,x-l,H);}
      }
      st.push_back(x);
    }
  }
  return best;
}

static string stitch(const vector<string>&paths,const string&out){
  Bytes icc=profileOf(paths[0]);
  for(auto&p:paths)profileOf(p);
  // 1. Registration on small 8-bit copies
  vector<detail::ImageFeatures> feats(paths.size()); vector<Size> sizes; double ws=0;
  auto sift=SIFT::create(4000);
  for(size_t i=0;i<paths.size();i++){
    Mat m=load(paths[i]),g; sizes.push_back(m.size());
    if(ws==0)ws=std::min(1.0,std::sqrt(1.2e6/m.total()));
    m.convertTo(g,CV_8U,1/257.0); resize(g,g,Size(),ws,ws,INTER_AREA);
    detail::computeImageFeatures(sift,g,feats[i]); feats[i].img_idx=i;
  }
  vector<detail::MatchesInfo> matches;
  detail::BestOf2NearestMatcher(false,0.3f)(feats,matches);
  vector<int> keep=detail::leaveBiggestComponent(feats,matches,1.0f);
  if(keep.size()<2)throw std::runtime_error("NOT ENOUGH OVERLAP");
  vector<detail::CameraParams> cams;
  if(!detail::HomographyBasedEstimator()(feats,matches,cams))throw std::runtime_error("CAMERA ESTIMATION FAILED");
  for(auto&c:cams)c.R.convertTo(c.R,CV_32F);
  detail::BundleAdjusterRay ba; ba.setConfThresh(1.0);
  if(!ba(feats,matches,cams))throw std::runtime_error("BUNDLE ADJUSTMENT FAILED");
  vector<Mat> Rs; for(auto&c:cams)Rs.push_back(c.R.clone());
  detail::waveCorrect(Rs,detail::WAVE_CORRECT_HORIZ);
  vector<double> fs; double yaw=0,pitch=0; int n=keep.size();
  for(int i=0;i<n;i++){
    cams[i].R=Rs[i]; fs.push_back(cams[i].focal);
    yaw=std::max(yaw,std::abs(std::atan2((double)Rs[i].at<float>(0,2),(double)Rs[i].at<float>(2,2))));
    pitch=std::max<double>(pitch,std::abs(std::asin(std::min<double>(1.0,std::max<double>(-1.0,Rs[i].at<float>(1,2))))));
  }
  std::sort(fs.begin(),fs.end()); double f=fs[n/2];
  // 2. Projection surface
  Ptr<WarperCreator> wc;
  if(yaw<0.6&&pitch<0.6)wc=makePtr<PlaneWarper>();
  else if(pitch<0.5)wc=makePtr<CylindricalWarper>();
  else wc=makePtr<SphericalWarper>();
  auto camK=[&](int i,double s){Mat K;cams[i].K().convertTo(K,CV_32F);K.rowRange(0,2)*=s/ws;return K;};
  // Limit output to about 60 MP to avoid running out of memory
  auto roiAll=[&](double s){auto w=wc->create(float(f*s/ws));Rect u;
    for(int i=0;i<n;i++){Size z=sizes[keep[i]];Rect r=w->warpRoi(Size(cvRound(z.width*s),cvRound(z.height*s)),camK(i,s),cams[i].R);u=i?(u|r):r;}return u;};
  double scale=std::min(1.0,std::sqrt(60e6/(double)roiAll(1.0).area()));
  double ss=std::min(scale,ws*0.4);
  // 3. Low-res warp, linear-light gains, graph-cut seams
  auto sw=wc->create(float(f*ss/ws));
  vector<Point> sc(n); vector<UMat> simg(n),smask(n); vector<Mat> lin(n),full(n);
  for(int i=0;i<n;i++){
    Mat m=load(paths[keep[i]]),a,wi,wm; m.convertTo(a,CV_32F,1/65535.0); resize(a,a,Size(),ss,ss,INTER_AREA);
    sc[i]=sw->warp(a,camK(i,ss),cams[i].R,INTER_LINEAR,BORDER_REFLECT,wi);
    sw->warp(Mat(a.size(),CV_8U,Scalar(255)),camK(i,ss),cams[i].R,INTER_NEAREST,BORDER_CONSTANT,wm);
    wm.copyTo(smask[i]); wi.convertTo(simg[i],CV_32F,255);
    lin[i]=wi.clone(); lin[i].forEach<Vec3f>([](Vec3f&p,const int*){for(int c=0;c<3;c++)p[c]=toLin(std::min(1.f,std::max(0.f,p[c])));});
    wm.copyTo(full[i]);
  }
  vector<Vec3d> gain(n,Vec3d(1,1,1));
  for(int c=0;c<3;c++){
    Mat A=Mat::zeros(n,n,CV_64F),b=Mat::zeros(n,1,CV_64F),x;
    for(int i=0;i<n;i++){A.at<double>(i,i)+=100;b.at<double>(i)+=100;
      for(int j=0;j<n;j++){
        Rect a(sc[i],lin[i].size()),d(sc[j],lin[j].size()),o=a&d; if(i==j||o.empty())continue;
        Mat both=full[i](o-sc[i])&full[j](o-sc[j]); double N=countNonZero(both); if(N<50)continue;
        double Ii=mean(lin[i](o-sc[i]),both)[c],Ij=mean(lin[j](o-sc[j]),both)[c],w=N/1000;
        A.at<double>(i,i)+=w*(Ii*Ii*2500+100);b.at<double>(i)+=w*100;
        A.at<double>(i,j)-=w*Ii*Ij*2500;
      }}
    solve(A,b,x,DECOMP_LU); for(int i=0;i<n;i++)gain[i][c]=x.at<double>(i);
  }
  for(int i=0;i<n;i++){Mat t;simg[i].copyTo(t);t.forEach<Vec3f>([&](Vec3f&p,const int*){for(int c=0;c<3;c++)p[c]=255*toEnc(toLin(std::max(0.f,p[c]/255))*(float)gain[i][c]);});t.copyTo(simg[i]);}
  detail::GraphCutSeamFinder(detail::GraphCutSeamFinderBase::COST_COLOR_GRAD).find(simg,sc,smask);
  simg.clear(); lin.clear();
  // 4. Full-resolution float multiband blend
  const int L=5,A=1<<L; Rect u=roiAll(scale);
  Size P((u.width+3*A)/A*A,(u.height+3*A)/A*A); Point org=u.tl()-Point(A,A);
  vector<Mat> acc(L+1),ws_(L+1);
  for(int l=0;l<=L;l++){Size z(P.width>>l,P.height>>l);acc[l]=Mat::zeros(z,CV_32FC3);ws_[l]=Mat::zeros(z,CV_32F);}
  Mat cover=Mat::zeros(P,CV_8U); auto fw=wc->create(float(f*scale/ws));
  for(int i=0;i<n;i++){
    Mat m=load(paths[keep[i]]),a,img,mask,seam,tmp;
    m.convertTo(a,CV_32F,1/65535.0); m.release();
    if(scale<1)resize(a,a,Size(),scale,scale,INTER_AREA);
    a.forEach<Vec3f>([&](Vec3f&p,const int*){for(int c=0;c<3;c++)p[c]=toEnc(std::min(1.f,toLin(p[c])*(float)gain[i][c]));});
    Point tl=fw->warp(a,camK(i,scale),cams[i].R,INTER_LANCZOS4,BORDER_REFLECT,img)-org;
    fw->warp(Mat(a.size(),CV_8U,Scalar(255)),camK(i,scale),cams[i].R,INTER_NEAREST,BORDER_CONSTANT,mask);
    a.release();
    dilate(smask[i],tmp,Mat()); resize(tmp,seam,mask.size(),0,0,INTER_LINEAR); seam&=mask;
    Rect r(tl,img.size()); cover(r)|=mask;
    Rect q(Point(std::max(0,(r.x-A)/A*A),std::max(0,(r.y-A)/A*A)),
           Point(std::min(P.width,(r.br().x+2*A)/A*A),std::min(P.height,(r.br().y+2*A)/A*A)));
    int t=r.y-q.y,b=q.br().y-r.br().y,le=r.x-q.x,ri=q.br().x-r.br().x;
    Mat g,w;
    copyMakeBorder(img,g,t,b,le,ri,BORDER_REFLECT); img.release();
    seam.convertTo(w,CV_32F,1/255.0); copyMakeBorder(w,w,t,b,le,ri,BORDER_CONSTANT);
    for(int l=0;l<=L;l++){
      Mat next,up,lap,w3,nw;
      if(l<L){pyrDown(g,next);pyrUp(next,up,g.size());subtract(g,up,lap);}else lap=g;
      Rect d(q.x>>l,q.y>>l,g.cols,g.rows);
      cvtColor(w,w3,COLOR_GRAY2BGR); multiply(lap,w3,w3);
      Mat da=acc[l](d),dw=ws_[l](d); da+=w3; dw+=w;
      if(l<L){pyrDown(w,nw);g=next;w=nw;}
    }
  }
  // 5. Collapse, crop, save 16-bit with P3 tags
  for(int l=0;l<=L;l++){Mat w3;cvtColor(ws_[l]+1e-6,w3,COLOR_GRAY2BGR);divide(acc[l],w3,acc[l]);ws_[l].release();}
  for(int l=L;l>0;l--){Mat up;pyrUp(acc[l],up,acc[l-1].size());acc[l-1]+=up;acc[l].release();}
  Rect crop=largestRect(cover); if(crop.empty())throw std::runtime_error("EMPTY RESULT");
  Mat res; acc[0](crop).convertTo(res,CV_16U,65535); acc[0].release();
  Bytes png; if(!imencode(".png",res,png))throw std::runtime_error("PNG ENCODE FAILED");
  Bytes tags=chunk("cICP",{12,13,0,1}); tags.insert(tags.end(),icc.begin(),icc.end());
  std::ofstream o(out,std::ios::binary);
  o.write((char*)png.data(),33); o.write((char*)tags.data(),tags.size()); o.write((char*)png.data()+33,png.size()-33);
  if(!o)throw std::runtime_error("WRITE FAILED");
  return "STITCHED "+std::to_string(n)+"/"+std::to_string(paths.size())+" "+std::to_string(res.cols)+"x"+std::to_string(res.rows)+(scale<1?" (SCALED FOR MEMORY)":"");
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_stitchp3_pano_MainActivity_nativeStitchPanorama(JNIEnv*env,jobject,jobjectArray in,jstring out){
  auto str=[&](jstring s){const char*c=env->GetStringUTFChars(s,nullptr);string r(c);env->ReleaseStringUTFChars(s,c);return r;};
  string msg;
  try{
    vector<string> p; for(int i=0;i<env->GetArrayLength(in);i++)p.push_back(str((jstring)env->GetObjectArrayElement(in,i)));
    if(p.size()<2)throw std::runtime_error("NEED 2 IMAGES");
    msg=stitch(p,str(out));
  }catch(const std::exception&e){msg=string("FAILED // ")+e.what();}
  return env->NewStringUTF(msg.c_str());
}
