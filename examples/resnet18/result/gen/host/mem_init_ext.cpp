
/// ------------------------------------------------------------------- ///
/// The following code segment is for the initialization of constant 
/// values in external memory.
/// You should copy them to the host software and do some adaptations.
/// ------------------------------------------------------------------- ///

#define HCA_DDR_BASE /** your ddr base address **/

float const_42[64];
float const_43[64][3][7][7];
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
float const_82[1000][512];
float const_83[1000];

/// Read data from external bins
/// You should implement the code reading from external bin files and fill
/// the buffer... Caution the endian!
/// ...
/// ...
/// ...

memcpy((void*)(HCA_DDR_BASE + 341890048), (void*)(const_54), 512);
memcpy((void*)(HCA_DDR_BASE + 351327232), (void*)(const_55), 589824);
memcpy((void*)(HCA_DDR_BASE + 190895104), (void*)(const_70), 1024);
memcpy((void*)(HCA_DDR_BASE + 238081024), (void*)(const_67), 131072);
memcpy((void*)(HCA_DDR_BASE + 360764416), (void*)(const_52), 512);
memcpy((void*)(HCA_DDR_BASE + 417387520), (void*)(const_46), 256);
memcpy((void*)(HCA_DDR_BASE + 304141312), (void*)(const_58), 512);
memcpy((void*)(HCA_DDR_BASE + 115397632), (void*)(const_78), 2048);
memcpy((void*)(HCA_DDR_BASE + 275829760), (void*)(const_63), 1179648);
memcpy((void*)(HCA_DDR_BASE + 389075968), (void*)(const_51), 147456);
memcpy((void*)(HCA_DDR_BASE + 134272000), (void*)(const_76), 2048);
memcpy((void*)(HCA_DDR_BASE + 87086080), (void*)(const_82), 2048000);
memcpy((void*)(HCA_DDR_BASE + 256955392), (void*)(const_65), 2359296);
memcpy((void*)(HCA_DDR_BASE + 153146368), (void*)(const_74), 2048);
memcpy((void*)(HCA_DDR_BASE + 228643840), (void*)(const_66), 1024);
memcpy((void*)(HCA_DDR_BASE + 105960448), (void*)(const_81), 9437184);
memcpy((void*)(HCA_DDR_BASE + 332452864), (void*)(const_57), 32768);
memcpy((void*)(HCA_DDR_BASE + 445699072), (void*)(const_45), 147456);
memcpy((void*)(HCA_DDR_BASE + 436261888), (void*)(const_44), 256);
memcpy((void*)(HCA_DDR_BASE + 219206656), (void*)(const_69), 2359296);
memcpy((void*)(HCA_DDR_BASE + 294704128), (void*)(const_61), 589824);
memcpy((void*)(HCA_DDR_BASE + 407950336), (void*)(const_49), 147456);
memcpy((void*)(HCA_DDR_BASE + 143709184), (void*)(const_77), 524288);
memcpy((void*)(HCA_DDR_BASE + 464573440), (void*)(const_43), 37632);
memcpy((void*)(HCA_DDR_BASE + 370201600), (void*)(const_53), 294912);
memcpy((void*)(HCA_DDR_BASE + 323015680), (void*)(const_56), 512);
memcpy((void*)(HCA_DDR_BASE + 455136256), (void*)(const_42), 256);
memcpy((void*)(HCA_DDR_BASE + 181457920), (void*)(const_73), 4718592);
memcpy((void*)(HCA_DDR_BASE + 313578496), (void*)(const_59), 589824);
memcpy((void*)(HCA_DDR_BASE + 124834816), (void*)(const_79), 9437184);
memcpy((void*)(HCA_DDR_BASE + 162583552), (void*)(const_75), 9437184);
memcpy((void*)(HCA_DDR_BASE + 96523264), (void*)(const_80), 2048);
memcpy((void*)(HCA_DDR_BASE + 247518208), (void*)(const_64), 1024);
memcpy((void*)(HCA_DDR_BASE + 77648896), (void*)(const_83), 4000);
memcpy((void*)(HCA_DDR_BASE + 379638784), (void*)(const_50), 256);
memcpy((void*)(HCA_DDR_BASE + 285266944), (void*)(const_60), 512);
memcpy((void*)(HCA_DDR_BASE + 266392576), (void*)(const_62), 1024);
memcpy((void*)(HCA_DDR_BASE + 209769472), (void*)(const_68), 1024);
memcpy((void*)(HCA_DDR_BASE + 200332288), (void*)(const_71), 2359296);
memcpy((void*)(HCA_DDR_BASE + 398513152), (void*)(const_48), 256);
memcpy((void*)(HCA_DDR_BASE + 426824704), (void*)(const_47), 147456);
memcpy((void*)(HCA_DDR_BASE + 172020736), (void*)(const_72), 2048);
