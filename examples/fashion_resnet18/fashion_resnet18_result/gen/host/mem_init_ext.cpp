
/// ------------------------------------------------------------------- ///
/// The following code segment is for the initialization of constant 
/// values in external memory.
/// You should copy them to the host software and do some adaptations.
/// ------------------------------------------------------------------- ///

#define HCA_DDR_BASE /** your ddr base address **/

float const_42[64];
float const_43[64][1][7][7];
float const_44[64];
float const_45[64][64][3][3];
float const_46[64];
float const_47[64][64][3][3];
float const_48[64];
float const_49[64][64][3][3];
float const_50[64];
float const_51[64][64][3][3];
float const_52[128];
float const_53[128][64][3][3];
float const_54[128];
float const_55[128][128][3][3];
float const_56[128];
float const_57[128][64][1][1];
float const_58[128];
float const_59[128][128][3][3];
float const_60[128];
float const_61[128][128][3][3];
float const_62[256];
float const_63[256][128][3][3];
float const_64[256];
float const_65[256][256][3][3];
float const_66[256];
float const_67[256][128][1][1];
float const_68[256];
float const_69[256][256][3][3];
float const_70[256];
float const_71[256][256][3][3];
float const_72[512];
float const_73[512][256][3][3];
float const_74[512];
float const_75[512][512][3][3];
float const_76[512];
float const_77[512][256][1][1];
float const_78[512];
float const_79[512][512][3][3];
float const_80[512];
float const_81[512][512][3][3];
float const_82[10][512];
float const_83[10];

/// Read data from external bins
/// You should implement the code reading from external bin files and fill
/// the buffer... Caution the endian!
/// ...
/// ...
/// ...

memcpy((void*)(HCA_DDR_BASE + 81106944), (void*)(const_77), 524288);
memcpy((void*)(HCA_DDR_BASE + 99981312), (void*)(const_75), 9437184);
memcpy((void*)(HCA_DDR_BASE + 401971200), (void*)(const_43), 12544);
memcpy((void*)(HCA_DDR_BASE + 383096832), (void*)(const_45), 147456);
memcpy((void*)(HCA_DDR_BASE + 354785280), (void*)(const_46), 256);
memcpy((void*)(HCA_DDR_BASE + 345348096), (void*)(const_49), 147456);
memcpy((void*)(HCA_DDR_BASE + 317036544), (void*)(const_50), 256);
memcpy((void*)(HCA_DDR_BASE + 147167232), (void*)(const_68), 1024);
memcpy((void*)(HCA_DDR_BASE + 269850624), (void*)(const_57), 32768);
memcpy((void*)(HCA_DDR_BASE + 203790336), (void*)(const_62), 1024);
memcpy((void*)(HCA_DDR_BASE + 43358208), (void*)(const_81), 9437184);
memcpy((void*)(HCA_DDR_BASE + 392534016), (void*)(const_42), 256);
memcpy((void*)(HCA_DDR_BASE + 335910912), (void*)(const_48), 256);
memcpy((void*)(HCA_DDR_BASE + 156604416), (void*)(const_69), 2359296);
memcpy((void*)(HCA_DDR_BASE + 128292864), (void*)(const_70), 1024);
memcpy((void*)(HCA_DDR_BASE + 241539072), (void*)(const_58), 512);
memcpy((void*)(HCA_DDR_BASE + 307599360), (void*)(const_53), 294912);
memcpy((void*)(HCA_DDR_BASE + 184915968), (void*)(const_64), 1024);
memcpy((void*)(HCA_DDR_BASE + 288724992), (void*)(const_55), 589824);
memcpy((void*)(HCA_DDR_BASE + 232101888), (void*)(const_61), 589824);
memcpy((void*)(HCA_DDR_BASE + 166041600), (void*)(const_66), 1024);
memcpy((void*)(HCA_DDR_BASE + 279287808), (void*)(const_54), 512);
memcpy((void*)(HCA_DDR_BASE + 250976256), (void*)(const_59), 589824);
memcpy((void*)(HCA_DDR_BASE + 137730048), (void*)(const_71), 2359296);
memcpy((void*)(HCA_DDR_BASE + 175478784), (void*)(const_67), 131072);
memcpy((void*)(HCA_DDR_BASE + 109418496), (void*)(const_72), 2048);
memcpy((void*)(HCA_DDR_BASE + 260413440), (void*)(const_56), 512);
memcpy((void*)(HCA_DDR_BASE + 71669760), (void*)(const_76), 2048);
memcpy((void*)(HCA_DDR_BASE + 194353152), (void*)(const_65), 2359296);
memcpy((void*)(HCA_DDR_BASE + 62232576), (void*)(const_79), 9437184);
memcpy((void*)(HCA_DDR_BASE + 118855680), (void*)(const_73), 4718592);
memcpy((void*)(HCA_DDR_BASE + 90544128), (void*)(const_74), 2048);
memcpy((void*)(HCA_DDR_BASE + 213227520), (void*)(const_63), 1179648);
memcpy((void*)(HCA_DDR_BASE + 373659648), (void*)(const_44), 256);
memcpy((void*)(HCA_DDR_BASE + 364222464), (void*)(const_47), 147456);
memcpy((void*)(HCA_DDR_BASE + 15046656), (void*)(const_83), 40);
memcpy((void*)(HCA_DDR_BASE + 222664704), (void*)(const_60), 512);
memcpy((void*)(HCA_DDR_BASE + 298162176), (void*)(const_52), 512);
memcpy((void*)(HCA_DDR_BASE + 326473728), (void*)(const_51), 147456);
memcpy((void*)(HCA_DDR_BASE + 24483840), (void*)(const_82), 20480);
memcpy((void*)(HCA_DDR_BASE + 33921024), (void*)(const_80), 2048);
memcpy((void*)(HCA_DDR_BASE + 52795392), (void*)(const_78), 2048);
