// Diagnostic only: explicit Vulkan host pointer imports, coherent GPU compute,
// fd-backed output. All ranges remain mapped through vkFreeMemory.
#define _GNU_SOURCE
#include <vulkan/vulkan.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <errno.h>
#include <linux/udmabuf.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>

#define VK(x) do { VkResult r=(x); if(r!=VK_SUCCESS){fprintf(stderr,"%s: %d\n",#x,r);exit(1);} } while(0)
#define SYS(x) do { if(!(x)){perror(#x);exit(1);} } while(0)
typedef struct { VkBuffer buffer; VkDeviceMemory memory; } Buffer;
static VkDevice dev;
static VkPhysicalDevice physical;
static VkPhysicalDeviceMemoryProperties mem;
static PFN_vkGetMemoryHostPointerPropertiesEXT pointer_properties;
static size_t bytes;
static PFN_vkGetMemoryFdPropertiesKHR fd_properties;
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1000.0+t.tv_nsec/1e6;}
static double cpu(void){struct timespec t;clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec*1000.0+t.tv_nsec/1e6;}
static Buffer import(void *ptr, const char *label) {
    Buffer b={0};
    VkExternalMemoryBufferCreateInfo ext={.sType=VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};
    VkBufferCreateInfo bi={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.pNext=&ext,.size=bytes,.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,.sharingMode=VK_SHARING_MODE_EXCLUSIVE};
    VK(vkCreateBuffer(dev,&bi,NULL,&b.buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev,b.buffer,&req);
    VkMemoryHostPointerPropertiesEXT prop={.sType=VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    VK(pointer_properties(dev,VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,ptr,&prop));
    uint32_t mask=req.memoryTypeBits&prop.memoryTypeBits,chosen=UINT32_MAX;
    for(uint32_t i=0;i<mem.memoryTypeCount;i++){
        VkMemoryPropertyFlags f=mem.memoryTypes[i].propertyFlags;
        if((mask&(1u<<i))&&(f&(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))==(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)){
            chosen=i;if(f&VK_MEMORY_PROPERTY_HOST_CACHED_BIT)break;
        }
    }
    fprintf(stderr,"%s ptr=%p req=%lu align=%lu host_mask=%x buffer_mask=%x type=%u flags=%x\n",label,ptr,(unsigned long)req.size,(unsigned long)req.alignment,prop.memoryTypeBits,req.memoryTypeBits,chosen,chosen==UINT32_MAX?0:mem.memoryTypes[chosen].propertyFlags);
    if(req.size>bytes||chosen==UINT32_MAX)exit(2);
    VkImportMemoryHostPointerInfoEXT imp={.sType=VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,.pHostPointer=ptr};
    VkMemoryAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.pNext=&imp,.allocationSize=bytes,.memoryTypeIndex=chosen};
    VK(vkAllocateMemory(dev,&ai,NULL,&b.memory));
    VK(vkBindBufferMemory(dev,b.buffer,b.memory,0));
    return b;
}
static int make_dma(int memfd) {
    SYS(!fcntl(memfd,F_ADD_SEALS,F_SEAL_SHRINK|F_SEAL_GROW));
    int control=open("/dev/udmabuf",O_RDWR|O_CLOEXEC);SYS(control>=0);
    struct udmabuf_create args={.memfd=memfd,.flags=UDMABUF_FLAGS_CLOEXEC,.size=bytes};
    int fd=ioctl(control,UDMABUF_CREATE,&args);SYS(fd>=0);close(control);
    char path[64],line[256];snprintf(path,sizeof path,"/proc/self/fdinfo/%d",fd);
    FILE *f=fopen(path,"r");
    if(f){while(fgets(line,sizeof line,f))if(!strncmp(line,"exp_name:",9)||!strncmp(line,"size:",5))fprintf(stderr,"dma_fd=%d %s",fd,line);fclose(f);}
    return fd;
}
static void sync_dma(int fd,uint64_t flags) {
    if(fd<0)return;
    struct dma_buf_sync sync={.flags=flags};
    int rc;do {rc=ioctl(fd,DMA_BUF_IOCTL_SYNC,&sync);}while(rc<0&&(errno==EINTR||errno==EAGAIN));
    SYS(rc==0);
}
static Buffer import_dma(int fd,const char *label) {
    Buffer b={0};
    VkPhysicalDeviceExternalBufferInfo ei={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    VkExternalBufferProperties ep={.sType=VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
    vkGetPhysicalDeviceExternalBufferProperties(physical,&ei,&ep);
    VkExternalMemoryFeatureFlags features=ep.externalMemoryProperties.externalMemoryFeatures;
    SYS(features&VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT);
    VkExternalMemoryBufferCreateInfo ext={.sType=VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    VkBufferCreateInfo bi={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.pNext=&ext,.size=bytes,.usage=ei.usage,.sharingMode=VK_SHARING_MODE_EXCLUSIVE};
    VK(vkCreateBuffer(dev,&bi,NULL,&b.buffer));
    VkMemoryRequirements req;vkGetBufferMemoryRequirements(dev,b.buffer,&req);
    VkMemoryFdPropertiesKHR props={.sType=VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
    VK(fd_properties(dev,VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,fd,&props));
    uint32_t mask=req.memoryTypeBits&props.memoryTypeBits,chosen=UINT32_MAX;int best=-1;
    for(uint32_t i=0;i<mem.memoryTypeCount;i++){
        if(!(mask&(1u<<i)))continue;
        VkMemoryPropertyFlags f=mem.memoryTypes[i].propertyFlags;
        int score=!!(f&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)*4+!!(f&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)*2+!!(f&VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if(score>best){best=score;chosen=i;}
    }
    fprintf(stderr,"%s dma_fd=%d req=%lu fd_mask=%x buffer_mask=%x type=%u flags=%x features=%x\n",label,fd,(unsigned long)req.size,props.memoryTypeBits,req.memoryTypeBits,chosen,chosen==UINT32_MAX?0:mem.memoryTypes[chosen].propertyFlags,features);
    SYS(req.size<=bytes&&chosen!=UINT32_MAX);
    int duplicate=fcntl(fd,F_DUPFD_CLOEXEC,0);SYS(duplicate>=0);
    VkMemoryDedicatedAllocateInfo dedicated={.sType=VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,.buffer=b.buffer};
    VkImportMemoryFdInfoKHR imp={.sType=VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,.pNext=(features&VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT)?&dedicated:NULL,.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,.fd=duplicate};
    VkMemoryAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.pNext=&imp,.allocationSize=bytes,.memoryTypeIndex=chosen};
    VkResult r=vkAllocateMemory(dev,&ai,NULL,&b.memory);
    if(r!=VK_SUCCESS){close(duplicate);fprintf(stderr,"DMA import failed: %d\n",r);exit(1);}
    VK(vkBindBufferMemory(dev,b.buffer,b.memory,0));return b;
}
static void dma_ownership(VkCommandBuffer cmd,Buffer a,Buffer b,int in_dma,int out_dma,uint32_t qf,int acquire){
    VkBufferMemoryBarrier barriers[2];uint32_t count=0;
    for(int i=0;i<2;i++){
        if((i==0?in_dma:out_dma)<0)continue;
        barriers[count++]=(VkBufferMemoryBarrier){.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask=acquire?0:VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT,
          .dstAccessMask=acquire?VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT:0,
          .srcQueueFamilyIndex=acquire?VK_QUEUE_FAMILY_EXTERNAL:qf,.dstQueueFamilyIndex=acquire?qf:VK_QUEUE_FAMILY_EXTERNAL,
          .buffer=i==0?a.buffer:b.buffer,.offset=0,.size=VK_WHOLE_SIZE};
    }
    if(count)vkCmdPipelineBarrier(cmd,acquire?VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT:VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      acquire?VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT:VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,0,0,NULL,count,barriers,0,NULL);
}
static void release(Buffer b){vkDestroyBuffer(dev,b.buffer,NULL);vkFreeMemory(dev,b.memory,NULL);}
static void smaps(void *p,size_t n,const char *label) {
    FILE *f=fopen("/proc/self/smaps","r");SYS(f);
    unsigned long start,end,lo=(unsigned long)p,hi=lo+n;
    char line[512];int selected=0;unsigned long rss=0,anon=0,priv=0,shared=0,locked=0,k,covered=0;
    while(fgets(line,sizeof line,f)){
        if(sscanf(line,"%lx-%lx",&start,&end)==2){selected=start>=lo&&end<=hi;if(selected)covered+=end-start;continue;}
        if(!selected)continue;
        if(sscanf(line,"Rss: %lu",&k)==1)rss+=k;
        if(sscanf(line,"Anonymous: %lu",&k)==1)anon+=k;
        if(sscanf(line,"Private_Dirty: %lu",&k)==1)priv+=k;
        if(sscanf(line,"Shared_Dirty: %lu",&k)==1)shared+=k;
        if(sscanf(line,"Locked: %lu",&k)==1)locked+=k;
    }
    fclose(f);if(covered!=n){fprintf(stderr,"%s smaps unavailable: mapping merged or split across boundary\n",label);return;}fprintf(stderr,"%s smaps_kib rss=%lu anonymous=%lu private_dirty=%lu shared_dirty=%lu locked=%lu\n",label,rss,anon,priv,shared,locked);
}
int main(int argc,char **argv){
    if(argc!=5){fprintf(stderr,"usage: %s shader.spv input-file rounds file-file|anon-file|anon-anon|file-anon|dma-dma|anon-dma|dma-anon\n",argv[0]);return 2;}
    int fd=open(argv[2],O_RDONLY);SYS(fd>=0);
    struct stat st;SYS(!fstat(fd,&st));bytes=st.st_size;SYS(bytes>0&&bytes%4096==0&&bytes%512==0);
    void *in=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE,fd,0);SYS(in!=MAP_FAILED);
    int outfd=memfd_create("vk-import-output",MFD_CLOEXEC|MFD_ALLOW_SEALING);SYS(outfd>=0);SYS(!ftruncate(outfd,bytes));
    void *out=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,outfd,0);SYS(out!=MAP_FAILED);
    if(!strncmp(argv[4],"anon-",5)){void *p=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);SYS(p!=MAP_FAILED);memcpy(p,in,bytes);munmap(in,bytes);in=p;}
    if(strstr(argv[4],"-anon")){munmap(out,bytes);out=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);SYS(out!=MAP_FAILED);}
    int in_dma=-1,out_dma=-1,in_memfd=-1;
    if(!strncmp(argv[4],"dma-",4)){
        in_memfd=memfd_create("vk-import-input",MFD_CLOEXEC|MFD_ALLOW_SEALING);SYS(in_memfd>=0);SYS(!ftruncate(in_memfd,bytes));
        void *p=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,in_memfd,0);SYS(p!=MAP_FAILED);
        in_dma=make_dma(in_memfd);sync_dma(in_dma,DMA_BUF_SYNC_START|DMA_BUF_SYNC_WRITE);
        memcpy(p,in,bytes);sync_dma(in_dma,DMA_BUF_SYNC_END|DMA_BUF_SYNC_WRITE);munmap(in,bytes);in=p;
    }
    if(strstr(argv[4],"-dma"))out_dma=make_dma(outfd);
    // Warm source pages without modifying them.
    sync_dma(in_dma,DMA_BUF_SYNC_START|DMA_BUF_SYNC_READ);
    volatile uint32_t warm=0;for(size_t i=0;i<bytes/4;i+=1024)warm^=((uint32_t*)in)[i];
    (void)warm;sync_dma(in_dma,DMA_BUF_SYNC_END|DMA_BUF_SYNC_READ);
    smaps(in,bytes,"input-before");
    smaps(out,bytes,"output-before");
    VkApplicationInfo app={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.apiVersion=VK_API_VERSION_1_2};
    VkInstanceCreateInfo ii={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app};
    VkInstance instance;VK(vkCreateInstance(&ii,NULL,&instance));
    uint32_t count=0;VK(vkEnumeratePhysicalDevices(instance,&count,NULL));SYS(count>0);
    VkPhysicalDevice *devices=calloc(count,sizeof *devices);SYS(devices);VK(vkEnumeratePhysicalDevices(instance,&count,devices));
    for(uint32_t i=0;i<count;i++){VkPhysicalDeviceProperties p;vkGetPhysicalDeviceProperties(devices[i],&p);if(p.deviceType==VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU){physical=devices[i];break;}}
    SYS(physical);free(devices);
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 pp={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,.pNext=&hp};
    vkGetPhysicalDeviceProperties2(physical,&pp);fprintf(stderr,"device=%s import_alignment=%lu\n",pp.properties.deviceName,(unsigned long)hp.minImportedHostPointerAlignment);
    SYS((uintptr_t)in%hp.minImportedHostPointerAlignment==0&&(uintptr_t)out%hp.minImportedHostPointerAlignment==0&&bytes%hp.minImportedHostPointerAlignment==0);
    vkGetPhysicalDeviceMemoryProperties(physical,&mem);
    uint32_t families=0;vkGetPhysicalDeviceQueueFamilyProperties(physical,&families,NULL);
    VkQueueFamilyProperties *qs=calloc(families,sizeof *qs);SYS(qs);vkGetPhysicalDeviceQueueFamilyProperties(physical,&families,qs);
    uint32_t qf=0;while(qf<families&&!(qs[qf].queueFlags&VK_QUEUE_COMPUTE_BIT))qf++;SYS(qf<families);free(qs);
    float priority=1.0;VkDeviceQueueCreateInfo qi={.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueFamilyIndex=qf,.queueCount=1,.pQueuePriorities=&priority};
    const char *extensions[]={VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME,VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME};
    VkDeviceCreateInfo di={.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.queueCreateInfoCount=1,.pQueueCreateInfos=&qi,.enabledExtensionCount=(in_dma>=0||out_dma>=0)?3:1,.ppEnabledExtensionNames=extensions};
    VK(vkCreateDevice(physical,&di,NULL,&dev));VkQueue q;vkGetDeviceQueue(dev,qf,0,&q);
    pointer_properties=(PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(dev,"vkGetMemoryHostPointerPropertiesEXT");SYS(pointer_properties);
    fd_properties=(PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(dev,"vkGetMemoryFdPropertiesKHR");
    if(in_dma>=0||out_dma>=0)SYS(fd_properties);
    double t=now(),c=cpu();
    Buffer a=in_dma<0?import(in,"input"):import_dma(in_dma,"input");
    Buffer b=out_dma<0?import(out,"output"):import_dma(out_dma,"output");
    fprintf(stderr,"import_wall_ms=%.3f import_cpu_ms=%.3f\n",now()-t,cpu()-c);
    smaps(in,bytes,"input-after-import");smaps(out,bytes,"output-after-import");
    VkDescriptorSetLayoutBinding bindings[2]={{.binding=0,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=1,.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT},{.binding=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=1,.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo li={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,.bindingCount=2,.pBindings=bindings};
    VkDescriptorSetLayout layout;VK(vkCreateDescriptorSetLayout(dev,&li,NULL,&layout));
    VkPipelineLayoutCreateInfo pli={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.setLayoutCount=1,.pSetLayouts=&layout};
    VkPipelineLayout pl;VK(vkCreatePipelineLayout(dev,&pli,NULL,&pl));
    FILE *shader=fopen(argv[1],"rb");SYS(shader);SYS(!fseek(shader,0,SEEK_END));long len=ftell(shader);SYS(len>0&&len%4==0);rewind(shader);uint32_t *code=malloc(len);SYS(code);SYS(fread(code,1,len,shader)==(size_t)len);fclose(shader);
    VkShaderModuleCreateInfo si={.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=len,.pCode=code};VkShaderModule sm;VK(vkCreateShaderModule(dev,&si,NULL,&sm));free(code);
    VkComputePipelineCreateInfo ci={.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,.stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=sm,.pName="main"},.layout=pl};
    VkPipeline pipeline;VK(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&ci,NULL,&pipeline));
    VkDescriptorPoolSize ps={.type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=2};
    VkDescriptorPoolCreateInfo pi={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,.maxSets=1,.poolSizeCount=1,.pPoolSizes=&ps};VkDescriptorPool pool;VK(vkCreateDescriptorPool(dev,&pi,NULL,&pool));
    VkDescriptorSetAllocateInfo dai={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,.descriptorPool=pool,.descriptorSetCount=1,.pSetLayouts=&layout};VkDescriptorSet set;VK(vkAllocateDescriptorSets(dev,&dai,&set));
    VkDescriptorBufferInfo infos[2]={{.buffer=a.buffer,.range=bytes},{.buffer=b.buffer,.range=bytes}};
    VkWriteDescriptorSet writes[2]={{.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=set,.dstBinding=0,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&infos[0]},{.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=set,.dstBinding=1,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&infos[1]}};
    vkUpdateDescriptorSets(dev,2,writes,0,NULL);
    VkCommandPoolCreateInfo cpi={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,.queueFamilyIndex=qf};VkCommandPool cp;VK(vkCreateCommandPool(dev,&cpi,NULL,&cp));
    VkCommandBufferAllocateInfo cai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=cp,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=1};VkCommandBuffer cmd;VK(vkAllocateCommandBuffers(dev,&cai,&cmd));
    VkCommandBufferBeginInfo begin={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};VK(vkBeginCommandBuffer(cmd,&begin));
    VkMemoryBarrier before={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT,.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&before,0,NULL,0,NULL);
    dma_ownership(cmd,a,b,in_dma,out_dma,qf,1);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&set,0,NULL);
    uint32_t groups=bytes/512;SYS(groups<=pp.properties.limits.maxComputeWorkGroupCount[0]);vkCmdDispatch(cmd,groups,1,1);
    VkMemoryBarrier after={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT,.dstAccessMask=VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&after,0,NULL,0,NULL);dma_ownership(cmd,a,b,in_dma,out_dma,qf,0);VK(vkEndCommandBuffer(cmd));
    VkFenceCreateInfo fi={.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};VkFence fence;VK(vkCreateFence(dev,&fi,NULL,&fence));
    VkSubmitInfo sub={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cmd};
    uint32_t *readback=malloc(bytes),*expected=malloc(bytes);SYS(readback&&expected);
    size_t off=0;
    while(off<bytes){ssize_t n=pread(fd,(char*)expected+off,bytes-off,off);SYS(n>0);off+=(size_t)n;}
    puts("round,bytes,wall_ms,cpu_ms,acquire_ms,acquire_cpu_ms,release_ms,release_cpu_ms");
    for(int i=-1;i<atoi(argv[3]);i++){
        // Reset output via the original shared file mapping, no Vulkan map.
        sync_dma(out_dma,DMA_BUF_SYNC_START|DMA_BUF_SYNC_WRITE);
        memset(out,0,bytes);
        sync_dma(out_dma,DMA_BUF_SYNC_END|DMA_BUF_SYNC_WRITE);
        VK(vkResetFences(dev,1,&fence));t=now();c=cpu();VK(vkQueueSubmit(q,1,&sub,fence));VK(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX));double wall=now()-t,cpums=cpu()-c;
        t=now();c=cpu();sync_dma(out_dma,DMA_BUF_SYNC_START|DMA_BUF_SYNC_READ);sync_dma(in_dma,DMA_BUF_SYNC_START|DMA_BUF_SYNC_READ);double acquire=now()-t,acquire_cpu=cpu()-c;
        if(strstr(argv[4],"-anon"))memcpy(readback,out,bytes);else SYS(pread(outfd,readback,bytes,0)==(ssize_t)bytes);
        for(size_t j=0;j<bytes/4;j++){if(readback[j]!=(expected[j]^0x5a5a5a5au)||((uint32_t*)in)[j]!=expected[j]){fprintf(stderr,"mismatch at %zu\n",j);return 3;}}
        t=now();c=cpu();sync_dma(out_dma,DMA_BUF_SYNC_END|DMA_BUF_SYNC_READ);sync_dma(in_dma,DMA_BUF_SYNC_END|DMA_BUF_SYNC_READ);double retire=now()-t,retire_cpu=cpu()-c;
        if(i>=0)printf("%d,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",i,bytes,wall,cpums,acquire,acquire_cpu,retire,retire_cpu);
    }
    smaps(in,bytes,"input-after-gpu");smaps(out,bytes,"output-after-gpu");
    free(expected);free(readback);vkDestroyFence(dev,fence,NULL);vkDestroyCommandPool(dev,cp,NULL);vkDestroyDescriptorPool(dev,pool,NULL);vkDestroyPipeline(dev,pipeline,NULL);vkDestroyShaderModule(dev,sm,NULL);vkDestroyPipelineLayout(dev,pl,NULL);vkDestroyDescriptorSetLayout(dev,layout,NULL);
    t=now();c=cpu();release(b);release(a);fprintf(stderr,"retire_wall_ms=%.3f retire_cpu_ms=%.3f\n",now()-t,cpu()-c);
    vkDestroyDevice(dev,NULL);vkDestroyInstance(instance,NULL);munmap(out,bytes);munmap(in,bytes);close(outfd);close(fd);if(in_dma>=0)close(in_dma);if(out_dma>=0)close(out_dma);if(in_memfd>=0)close(in_memfd);
    return 0;
}
